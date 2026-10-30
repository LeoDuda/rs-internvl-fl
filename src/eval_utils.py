"""
Generation and scoring for the four BigEarthNet.txt tasks.

Used by the federated clients (per-round validation accuracy) and by
``run_heldout_eval.py`` (benchmark evaluation, including the paper metrics:
binary/MCQ accuracy, captioning corpus BLEU-4, referring-expression mIoU).
"""

from __future__ import annotations

import math
import re
from typing import Any

import torch

try:
    import sacrebleu
    HAS_SACREBLEU = True
except ImportError:
    HAS_SACREBLEU = False

SCORED_TYPES = ("binary", "mcq", "captioning", "bounding box")
SCORE_MODES = ("threshold", "bleu", "miou")
WORD_F1_THRESHOLD = 0.5
BBOX_IOU_THRESHOLD = 0.5


def _tokens(text: str) -> set[str]:
    """Normalized token set (lowercased words/digits) for lenient matching."""
    return set(re.findall(r"[a-z0-9]+", _normalize(text)))


def _word_f1(generated: str, truth: str) -> float:
    """Token-set F1 between generated and reference (SQuAD-style)."""
    truth_tokens = _tokens(truth)
    generated_tokens = _tokens(generated)
    if not truth_tokens or not generated_tokens:
        return 0.0
    overlap = len(truth_tokens & generated_tokens)
    return 2.0 * overlap / (len(truth_tokens) + len(generated_tokens))


def _parse_bbox(text: str) -> tuple[float, float, float, float] | None:
    """Parse ``[x1 y1, x2 y2]``-style box text into (x1, y1, x2, y2).

    Returns None if fewer than four numbers can be extracted.
    """
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    if len(nums) < 4:
        return None
    x1, y1, x2, y2 = (float(n) for n in nums[:4])
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return x1, y1, x2, y2


def _bbox_iou(generated: str, truth: str) -> float:
    """Intersection-over-union between two box texts (0.0 if unparseable)."""
    a = _parse_bbox(generated)
    b = _parse_bbox(truth)
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _token_list(text: str) -> list[str]:
    """Ordered normalized tokens (lowercased words/digits) for n-gram metrics."""
    return re.findall(r"[a-z0-9]+", _normalize(text))


def _ngram_counts(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def corpus_bleu4(pairs: list[tuple[str, str]]) -> float | None:
    """Corpus-level BLEU-4 over ``(generated, truth)`` pairs.

    BigEarthNet.txt Table 8 captioning metric: modified n-gram precision with
    uniform 4-gram weights and brevity penalty, one reference per candidate.
    No smoothing: a corpus with zero 4-gram overlap scores 0.0. Returns
    ``None`` for empty input.
    """
    if not pairs:
        return None
    clipped = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    cand_len = 0
    ref_len = 0
    for generated, truth in pairs:
        cand = _token_list(generated)
        ref = _token_list(truth)
        cand_len += len(cand)
        ref_len += len(ref)
        for n in range(1, 5):
            cand_counts = _ngram_counts(cand, n)
            ref_counts = _ngram_counts(ref, n)
            for gram, count in cand_counts.items():
                clipped[n - 1] += min(count, ref_counts.get(gram, 0))
                totals[n - 1] += count
    if cand_len == 0 or any(t == 0 for t in totals) or any(c == 0 for c in clipped):
        return 0.0
    bp = 1.0 if cand_len >= ref_len else math.exp(1.0 - ref_len / cand_len)
    log_avg = sum(math.log(clipped[i] / totals[i]) for i in range(4)) / 4.0
    return bp * math.exp(log_avg)


def mean_iou(pairs: list[tuple[str, str]]) -> float | None:
    """Mean bounding-box IoU over ``(generated, truth)`` pairs.

    BigEarthNet.txt Table 8 referring-expression-detection metric. Predictions
    that cannot be parsed as a box count as 0.0 IoU. Returns ``None`` for
    empty input.
    """
    if not pairs:
        return None
    return sum(_bbox_iou(generated, truth) for generated, truth in pairs) / len(pairs)


def parse_prediction(type_name: str, text: str | None) -> str | None:
    """Extract a structured answer (``yes``/``no`` or a letter ``a``-``e``) from raw output.

    Binary: first word-boundary match of ``yes`` or ``no`` (so "yesterday" or
    "cannot" do not count).

    MCQ, in order: (1) the leading letter of the output; (2) a letter followed by
    ``)`` or ``.`` (e.g. "The answer is c)"); (3) any standalone letter a-e.

    Returns ``None`` if nothing matches.
    """
    text = text.strip().lower()
    if type_name == "binary":
        for label in ("yes", "no"):
            if re.search(rf"\b{label}\b", text):
                return label
    elif type_name == "mcq":
        # Trained models lead with the answer letter. Match the leading character
        # first: it covers clean single-letter answers and degenerate outputs
        # ("c, c, c...", "d, b) b) b)..."), where the intended answer is token 1.
        lead = re.match(r"\s*([a-e])", text)
        if lead:
            return lead.group(1)
        # Fallback for prose answers (e.g. "The answer is c)") where the leading
        # character is not the answer.
        for letter in ("a", "b", "c", "d", "e"):
            if re.search(rf"\b{letter}[)\.]", text):
                return letter
        m = re.search(r"\b([a-e])\b", text)
        if m:
            return m.group(1)
    return None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def generate_answer(
    model,
    processor,
    record: dict[str, Any],
    max_new_tokens: int = 128,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> tuple[str, str]:
    """Generate the model's answer for one record; returns ``(prompt_text, answer)``.

    The prompt is built with the InternVL3 chat template from the record's user
    message and RGB image(s); the S1/S2 tensors are passed to
    ``RSInternVL.generate``.
    """
    images = list(record.get("images") or [])
    messages = [{"role": "user", "content": [
        *[{"type": "image", "image": img} for img in images],
        {"type": "text", "text": record["messages"][0]["content"]},
    ]}]
    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)

    sensors = {}
    for key in ("s1_tensor", "s2_tensor"):
        tensor = record.get(key)
        if tensor is not None:
            tensor = tensor.to(model.device)
            sensors[key] = tensor.unsqueeze(0) if tensor.dim() == 3 else tensor

    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            pixel_values=inputs.get("pixel_values"),
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            **sensors,
        )
    return prompt_text, processor.decode(generated[0], skip_special_tokens=True).strip()


def evaluate_task_accuracy(
    model,
    processor,
    records,
    max_new_tokens: int = 128,
    score_mode: str = "threshold",
    samples_out: list[dict[str, Any]] | None = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> dict[str, Any]:
    """Generate an answer for every record and score it per task type.

    Per-sample hit (``correct``), used for every accuracy number:

    - binary / mcq: the parsed answer (``parse_prediction``) equals the reference.
    - captioning:   token-set word F1 >= ``WORD_F1_THRESHOLD`` (0.5).
    - bounding box: IoU >= ``BBOX_IOU_THRESHOLD`` (0.5).

    ``score_mode`` only changes what is summed into the per-type score:
    ``threshold`` sums the hits above; ``bleu`` sums the sentence-level BLEU of
    each caption (sacrebleu if installed, else word F1); ``miou`` sums the IoU of
    each box. The paper metrics (corpus BLEU-4, mIoU) are computed separately from
    ``samples_out`` by ``run_heldout_eval.py``.

    If ``samples_out`` is given, one row per sample (type, prompt, truth,
    generated, correct) is appended to it.
    """
    if score_mode not in SCORE_MODES:
        raise ValueError(f"score_mode must be one of {SCORE_MODES}, got {score_mode!r}.")

    per_type: dict[str, dict[str, float]] = {t: {"correct": 0, "total": 0} for t in SCORED_TYPES}

    model.eval()
    for example in records:
        type_name = example["type"]
        if type_name not in per_type:
            continue
        prompt, generated = generate_answer(
            model, processor, example,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        true_answer = example["messages"][-1]["content"]

        if type_name in ("binary", "mcq"):
            predicted = parse_prediction(type_name, generated)
            correct = predicted is not None and predicted == true_answer.strip().lower()
            score = float(correct)
        elif type_name == "captioning":
            f1 = _word_f1(generated, true_answer)
            correct = f1 >= WORD_F1_THRESHOLD
            if score_mode == "bleu":
                score = sacrebleu.sentence_bleu(generated, [true_answer]).score / 100.0 if HAS_SACREBLEU else f1
                if HAS_SACREBLEU:
                    correct = score >= WORD_F1_THRESHOLD
            else:
                score = float(correct)
        else:  # bounding box
            iou = _bbox_iou(generated, true_answer)
            correct = iou >= BBOX_IOU_THRESHOLD
            score = iou if score_mode == "miou" else float(correct)

        per_type[type_name]["total"] += 1
        per_type[type_name]["correct"] += score
        if samples_out is not None:
            samples_out.append({
                "type": type_name,
                "prompt": prompt,
                "truth": true_answer,
                "generated": generated,
                "correct": bool(correct),
            })

    result: dict[str, Any] = {"per_type": per_type}
    total_correct = sum(v["correct"] for v in per_type.values())
    total_samples = sum(v["total"] for v in per_type.values())
    result["overall"] = round(total_correct / total_samples, 4) if total_samples else 0.0
    for type_name, counts in per_type.items():
        result[f"acc_{type_name.replace(' ', '_')}"] = (
            round(counts["correct"] / counts["total"], 4) if counts["total"] else 0.0
        )
        result[f"n_{type_name.replace(' ', '_')}"] = counts["total"]
    return result


def summarize_eval(result: dict[str, Any]) -> str:
    parts = [f"overall={result['overall']:.2%}"]
    for type_name in SCORED_TYPES:
        key = f"acc_{type_name.replace(' ', '_')}"
        n_key = f"n_{type_name.replace(' ', '_')}"
        if result["per_type"][type_name]["total"]:
            parts.append(f"{type_name}={result[key]:.2%}(n={result[n_key]})")
    return ", ".join(parts)
