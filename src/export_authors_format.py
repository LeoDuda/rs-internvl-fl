"""Convert our evaluation JSONL files to the input format of the official
BigEarthNet.txt evaluation scripts (BigEarthNet.txt-Code/Bench/eval/*.py).

The official scripts read a JSON file {"model": ..., "results": [...]} where each
result has type, category, question, response, predicted_answer and gt_answer.
This lets us score our predictions with the authors' unmodified metric code
(e.g. captioning BLEU-4 with their tokenization, plus ROUGE-L, METEOR, CIDEr,
BERTScore, SBERT cosine).

Usage:
    python src/export_authors_format.py results/eval_captioning_rs_centralized_full.jsonl
    # -> results/eval_captioning_rs_centralized_full.authors.json
    cd BigEarthNet.txt-Code/Bench/eval
    uv run eval_captioning.py --input /path/to/eval_captioning_rs_centralized_full.authors.json

Category: our JSONL has no category column. Bounding boxes get "point" /
"reference" from the prompt (a <point> tag marks the point subtask), so the
per-subtask mIoU of eval_bounding_box.py works. Binary and MCQ get category
None, so only the overall ("all") accuracy is meaningful for them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_QUESTION_RE = re.compile(r"<IMG_CONTEXT>\n(.*)<\|im_end\|>", re.S)


def _question(prompt: str) -> str:
    m = _QUESTION_RE.search(prompt)
    return m.group(1) if m else prompt


def _parse_numbers(text: str) -> list[float]:
    # Same regex as the authors' utils.parse_groundtruth (used for InternVL* predictions).
    return [float(x) for x in re.findall(r"-?\d*\.?\d+", text)]


def convert(rows: list[dict], model_name: str) -> dict:
    results = []
    for r in rows:
        typ = r["type"]
        response = r.get("generated") or ""
        truth = r.get("truth") or ""
        category = None
        predicted = response
        gt = truth
        if typ == "bounding box":
            category = "point" if "<point>" in r.get("prompt", "") else "reference"
            predicted = _parse_numbers(response.strip())
            gt = truth  # their script parses the GT string itself
        elif typ in ("binary", "mcq"):
            gt = truth.strip().lower()
        results.append({
            "type": typ,
            "category": category,
            "question": _question(r.get("prompt", "")),
            "response": response,
            "predicted_answer": predicted,
            "gt_answer": gt,
        })
    return {"model": model_name, "results": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="our eval_*.jsonl files")
    p.add_argument("--model_name", default="RS-InternVL (ours)",
                   help="value of the 'model' field (avoid 'geochat', 'glm', 'LHRS-Bot': "
                        "the official scripts special-case those names)")
    args = p.parse_args()
    for path in args.inputs:
        rows = [json.loads(line) for line in open(path)]
        out = Path(path).with_suffix(".authors.json")
        with open(out, "w") as f:
            json.dump(convert(rows, args.model_name), f, ensure_ascii=False)
        print(f"{path} -> {out} ({len(rows)} samples)")


if __name__ == "__main__":
    main()
