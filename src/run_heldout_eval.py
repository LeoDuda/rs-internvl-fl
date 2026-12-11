"""
Evaluate an RS-InternVL adapter on the BigEarthNet.txt test/bench splits.

Builds the records directly from the GeoTIFFs and scores a deterministic,
stratified sample per task type (``--per_type``, default 500) rather than the
full split. Records are built and scored in chunks so memory stays bounded.

Prints the paper metrics (BigEarthNet.txt Table 8): binary and MCQ accuracy,
captioning corpus BLEU-4, referring-expression mIoU (overall and split into
"point" and "no-point" prompts). Per-sample outputs go to a JSONL file plus a
``.meta.json`` provenance sidecar.

Usage:
    python src/run_heldout_eval.py \
        --checkpoint runs/fl_captioning/checkpoints/FL_global_model_round-019.pt \
        --splits bench --only_type captioning \
        --s1_dir $DATA_ROOT/BigEarthNet-S1 --s2_dir $DATA_ROOT/BigEarthNet-S2 \
        --hf_path $DATA_ROOT/bigearthnet-txt --device cuda --use_bf16

Zero-shot baseline (no adapter; note that the S1/S2 projections are then
randomly initialized):
    python src/run_heldout_eval.py --zero_shot --splits bench ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ben_data_utils import build_record, selftest_sensor_inputs  # noqa: E402
from data_loader import create_ben_dataset  # noqa: E402
from eval_utils import SCORE_MODES, SCORED_TYPES, corpus_bleu4, evaluate_task_accuracy, mean_iou  # noqa: E402
from model import (DEFAULT_MODEL_NAME_OR_PATH, apply_adapter_state, create_rs_internvl_model,  # noqa: E402
                   infer_uniform_lora_rank_from_state_dict)
from transformers import AutoProcessor  # noqa: E402


def _detect_run_tag(checkpoint: str | None, zero_shot: bool) -> str:
    """Infer whether a checkpoint is federated or centralized, for filenames.

    Federated checkpoints are written as ``FL_global_model_round-NNN.pt`` /
    ``FL_global_model_latest.pt`` (see checkpointing.py) or saved locally as
    ``<client>_local_round-NNN.pt`` (see client.py --save_local_adapter_dir).
    Centralized checkpoints are written as ``centralized_model_<task>.pt``
    (see train_centralized.py). Falls back to "centralized" for anything
    else (e.g. a manually renamed file) rather than guessing wrong silently.
    """
    if zero_shot:
        return "zero_shot"
    if not checkpoint:
        return "centralized"
    name = os.path.basename(checkpoint).lower()
    path = checkpoint.lower()
    if "/merged/" in path or path.startswith("merged/"):
        return "merged"
    if "fl_global_model" in name or "_local_round-" in name or "federated" in path:
        return "federated"
    return "centralized"


def _detect_run_name(checkpoint: str | None) -> str | None:
    """Short, human-readable run name from the checkpoint path, for filenames.

    checkpoints_captioning/FL_global_model_round-019.pt     -> captioning_r019
    runs/fl_captioning/checkpoints/FL_global_model_round-019.pt -> fl_captioning_r019
    checkpoints_captioning/FL_global_model_latest.pt        -> captioning_latest
    centralized_multitask/centralized_model_all.pt          -> centralized_multitask
    <dir>/centralized_model_<task>_centralized_<ts>.pt      -> <dir>_<ts>
    anything else (e.g. merged/fl_svd_r32_avg_proj0.pt)     -> file name without .pt
    """
    if not checkpoint:
        return None
    path = os.path.abspath(checkpoint)
    stem = os.path.splitext(os.path.basename(path))[0]
    parent_dir = os.path.dirname(path)
    if os.path.basename(parent_dir) in ("checkpoints", "checkpoint"):  # runs/<name>/checkpoints/...
        parent_dir = os.path.dirname(parent_dir)
    parent = re.sub(r"^checkpoints?_", "", os.path.basename(parent_dir))
    m = re.fullmatch(r"FL_global_model_round-(\d+)", stem)
    if m:
        name = f"{parent}_r{int(m.group(1)):03d}"
    elif stem == "FL_global_model_latest":
        name = f"{parent}_latest"
    elif stem.startswith("centralized_model_"):
        ts = re.search(r"_(\d{8}T\d{6})$", stem)
        name = f"{parent}_{ts.group(1)}" if ts else parent
    else:
        name = stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or None


def _unique_path(path: str) -> str:
    """Return ``path`` unchanged if it doesn't exist, else ``path`` with a
    numeric ``-2``, ``-3``, ... suffix inserted before the extension, so
    concurrent/repeated runs never silently clobber a previous result file."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{root}-{i}{ext}"):
        i += 1
    return f"{root}-{i}{ext}"


def _merge_results(total: dict[str, dict[str, int]], result: dict) -> None:
    for type_name in total:
        for key in ("correct", "total"):
            total[type_name][key] += result["per_type"][type_name][key]


def main():
    parser = argparse.ArgumentParser(description="Evaluate an RS-InternVL adapter on BigEarthNet.txt.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="LoRA checkpoint file, e.g. FL_global_model_round-019.pt. "
                             "Required unless --zero_shot is set.")
    parser.add_argument("--zero_shot", action="store_true",
                        help="Score the base model with no LoRA adapter at all (ignores --checkpoint). "
                             "Baseline for comparison against federated/centralized checkpoints, "
                             "scored with the exact same sampling/splits/metric.")
    parser.add_argument("--splits", type=str, default="test",
                        help="Comma-separated annotation splits to evaluate (e.g. bench or test,bench).")
    parser.add_argument("--model_name_or_path", type=str, default=None,
                        help=f"Base model (default: $MODEL_PATH, else {DEFAULT_MODEL_NAME_OR_PATH}).")
    parser.add_argument("--s1_dir", type=str, required=True)
    parser.add_argument("--s2_dir", type=str, required=True)
    parser.add_argument("--hf_path", type=str, default=None,
                        help="Local mirror of BigEarthNet.txt annotations (offline HPC).")
    parser.add_argument("--img_size", type=int, default=120)
    parser.add_argument("--per_type", type=int, default=500,
                        help="Max records scored per task type (stratified sample).")
    parser.add_argument("--only_type", type=str, default=None,
                        choices=SCORED_TYPES,
                        help="Evaluate a single task type (use for per-task adapters). Default: all 4 types.")
    parser.add_argument("--chunk_size", type=int, default=500,
                        help="Records built+scored at a time (memory bound).")
    parser.add_argument("--countries", type=str, default=None,
                        help="Comma-separated country filter for the evaluated split (e.g. 'Finland'). "
                             "Exact match on the annotation 'country' column. Default: all countries.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--repetition_penalty", type=float, default=1.0,
                        help="Optional decode-time repetition penalty (>=1.0); 1.0 = off. "
                             "Suppresses degeneration like 'c, c, c, ...' on MCQ.")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0,
                        help="Optional decode-time n-gram blocking (>0 = on). 0 = off.")
    parser.add_argument("--score_mode", type=str, default="threshold", choices=SCORE_MODES,
                        help="Per-type score in the summary (see eval_utils.evaluate_task_accuracy). "
                             "The paper metrics are always reported.")
    parser.add_argument("--out_jsonl", type=str, default=None,
                        help="Optional JSONL path to dump per-sample (type, truth, generated, hit). "
                             "If omitted, an auto-named, timestamped path is used (see --out_dir / "
                             "--run_tag) so repeated runs never overwrite each other. If given "
                             "explicitly and the file already exists, a numeric suffix is appended "
                             "rather than overwriting -- pass --overwrite_out_jsonl to force overwrite.")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Directory for the auto-named --out_jsonl (default: current directory). "
                             "Ignored if --out_jsonl is given explicitly.")
    parser.add_argument("--run_tag", type=str, default=None,
                        choices=("centralized", "federated", "merged", "zero_shot"),
                        help="Explicit run-type tag for the auto-named --out_jsonl filename. "
                             "Default: auto-detected from --checkpoint (a path containing "
                             "'FL_global_model' or 'federated' -> 'federated'; --zero_shot -> "
                             "'zero_shot'; otherwise 'centralized').")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Run name added to the auto-named --out_jsonl filename. Default: derived from "
                             "--checkpoint, e.g. checkpoints_captioning/FL_global_model_round-019.pt -> "
                             "captioning_r019.")
    parser.add_argument("--overwrite_out_jsonl", action="store_true",
                        help="Allow an explicitly-given --out_jsonl to overwrite an existing file "
                             "(default: auto-suffix instead, so no results are ever silently lost).")
    parser.add_argument("--s2_bands", type=str, default="rs", choices=("rs", "all"),
                        help="S2 bands read from disk ('rs' = 10 bands, no B01/B09). Part of the output file name.")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--use_fp16", action="store_true")
    args = parser.parse_args()

    if args.use_bf16 and args.use_fp16:
        raise ValueError("--use_bf16 and --use_fp16 are mutually exclusive.")
    if not args.zero_shot and not args.checkpoint:
        raise ValueError("--checkpoint is required unless --zero_shot is set.")
    torch_dtype = torch.bfloat16 if args.use_bf16 else (torch.float16 if args.use_fp16 else torch.float32)
    device = torch.device(args.device)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # --- Resolve the output JSONL path (timestamped, mode-tagged, non-clobbering) ---
    eval_countries = [c.strip() for c in args.countries.split(",") if c.strip()] if args.countries else None
    run_tag = args.run_tag or _detect_run_tag(args.checkpoint, args.zero_shot)
    if eval_countries:
        run_tag = f"{run_tag}_{'-'.join(c.replace(' ', '') for c in eval_countries)}"
    timestamp = time.strftime("%Y%m%dT%H%M%S")
    if args.out_jsonl:
        out_jsonl = args.out_jsonl
        if os.path.exists(out_jsonl) and not args.overwrite_out_jsonl:
            safe_path = _unique_path(out_jsonl)
            print(f"[info] --out_jsonl {out_jsonl!r} already exists; "
                  f"writing to {safe_path!r} instead (pass --overwrite_out_jsonl to overwrite).")
            out_jsonl = safe_path
    else:
        task_part = (args.only_type or "all").replace(" ", "_")
        out_dir = args.out_dir or "."
        run_name = args.run_name or (None if args.zero_shot else _detect_run_name(args.checkpoint))
        name_part = f"_{run_name}" if run_name else ""
        out_jsonl = os.path.join(
            out_dir,
            f"eval_{task_part}_{args.s2_bands}_{run_tag}{name_part}_{timestamp}.jsonl",
        )
    args.out_jsonl = out_jsonl
    print(f"[info] run_tag={run_tag}  out_jsonl={out_jsonl}")

    model_name = args.model_name_or_path or os.environ.get("MODEL_PATH") or DEFAULT_MODEL_NAME_OR_PATH
    print(f"Loading base model: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    if args.zero_shot:
        print("Zero-shot mode: no adapter (LoRA at init, S1/S2 projections randomly initialized).")
        model = create_rs_internvl_model(model_name_or_path=model_name, device=device, torch_dtype=torch_dtype)
    else:
        print("Loading adapter checkpoint...")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        lora_rank = infer_uniform_lora_rank_from_state_dict(state_dict)
        print(f"Detected uniform LoRA rank: {lora_rank}")
        model = create_rs_internvl_model(model_name_or_path=model_name, lora_rank=lora_rank,
                                         device=device, torch_dtype=torch_dtype)
        apply_adapter_state(model, state_dict)
    model.eval()

    print(f"Scanning splits={splits} ...")
    ds = create_ben_dataset(
        s1_dir=args.s1_dir,
        s2_dir=args.s2_dir,
        splits=splits,
        debug_size=0,
        img_size=args.img_size,
        auto_download=False,
        seed=args.seed,
        hf_path=args.hf_path,
        s2_bands=args.s2_bands,
        countries=eval_countries,
    )
    total_samples = len(ds)
    if eval_countries:
        print(f"[info] country filter: {eval_countries} -> {total_samples} samples")
        if total_samples == 0:
            raise ValueError(f"No samples for countries={eval_countries}; check spelling (exact match).")
    print(f"Split size: {total_samples}")

    selftest_sensor_inputs(ds, seed=args.seed)

    # Stratified per-type sampling: shuffle the indices of each task type and keep
    # up to --per_type of each (only --only_type if given).
    active_types = (args.only_type,) if args.only_type else SCORED_TYPES
    type_attr = ds.get_attribute("type")
    per_type_indices: dict[str, list[int]] = defaultdict(list)
    for idx, t in enumerate(type_attr):
        if t in active_types:
            per_type_indices[t].append(idx)
    rng = random.Random(args.seed)
    for t, idxs in per_type_indices.items():
        rng.shuffle(idxs)
        per_type_indices[t] = idxs[: args.per_type]

    selected = [i for t in active_types for i in per_type_indices.get(t, [])]
    plan = {t: len(per_type_indices.get(t, [])) for t in active_types}
    print(f"Stratified plan: {plan} (total {len(selected)})"
          + (f"  [--only_type={args.only_type}, other 3 types skipped entirely]" if args.only_type else ""))

    total_result: dict[str, dict[str, int]] = {t: {"correct": 0, "total": 0} for t in active_types}
    samples: list[dict] = []
    built = 0
    skipped = 0
    t0 = time.perf_counter()

    def score_chunk(chunk: list[dict]):
        nonlocal built
        result = evaluate_task_accuracy(model=model, processor=processor, records=chunk,
                                        max_new_tokens=args.max_new_tokens,
                                        score_mode=args.score_mode, samples_out=samples,
                                        repetition_penalty=args.repetition_penalty,
                                        no_repeat_ngram_size=args.no_repeat_ngram_size)
        _merge_results(total_result, result)
        built += len(chunk)
        print(f"  scored {built}/{len(selected)} "
              f"(elapsed {time.perf_counter() - t0:.1f}s)", flush=True)

    chunk: list[dict] = []
    for idx in selected:
        try:
            sample = ds[idx]
        except OSError:
            skipped += 1
            continue
        chunk.append(build_record(sample))
        if len(chunk) >= args.chunk_size:
            score_chunk(chunk)
            chunk = []
    if chunk:
        score_chunk(chunk)

    if skipped:
        print(f"Skipped {skipped} unreadable patches.")

    if args.out_jsonl:
        with open(args.out_jsonl, "w") as f:
            for row in samples:
                f.write(json.dumps(row) + "\n")
        print(f"Per-sample results -> {args.out_jsonl}")
        # Provenance sidecar: which checkpoint/settings produced this file.
        meta_path = re.sub(r"\.jsonl$", "", args.out_jsonl) + ".meta.json"
        meta = {
            "checkpoint": os.path.abspath(args.checkpoint) if args.checkpoint else None,
            "zero_shot": args.zero_shot,
            "only_type": args.only_type,
            "countries": args.countries,
            "splits": args.splits,
            "per_type": args.per_type,
            "n_samples": len(samples),
            "max_new_tokens": args.max_new_tokens,
            "score_mode": args.score_mode,
            "s2_bands": args.s2_bands,
            "seed": args.seed,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Provenance -> {meta_path}")

    print("=" * 60)
    model_desc = "ZERO-SHOT (base model, no LoRA)" if args.zero_shot else f"checkpoint={args.checkpoint}"
    print(f"MODEL={model_desc}")
    print(f"SPLITS={','.join(splits)}  sampled={built}  (split_total={total_samples})  "
          f"score_mode={args.score_mode}")
    overall_correct = sum(total_result[t]["correct"] for t in active_types)
    overall_total = sum(total_result[t]["total"] for t in active_types)
    print(f"HELDOUT overall={overall_correct / overall_total:.2%} "
          f"({overall_correct}/{overall_total})")
    for t in active_types:
        n = total_result[t]["total"]
        if n:
            print(f"  {t}: {total_result[t]['correct'] / n:.2%} ({total_result[t]['correct']}/{n})")

    cap_pairs = [(row["generated"], row["truth"]) for row in samples if row["type"] == "captioning"]
    bbox_pairs = [(row["generated"], row["truth"]) for row in samples if row["type"] == "bounding box"]
    bleu4 = corpus_bleu4(cap_pairs)
    miou = mean_iou(bbox_pairs)
    print("PAPER METRICS (BigEarthNet.txt Table 8):")
    for t in ("binary", "mcq"):
        if t not in total_result:
            continue  # skipped entirely via --only_type
        n = total_result[t]["total"]
        if n:
            print(f"  {t} accuracy: {total_result[t]['correct'] / n:.2%} "
                  f"({total_result[t]['correct']}/{n})")
    if bleu4 is not None:
        print(f"  captioning BLEU-4: {bleu4:.2%} (n={len(cap_pairs)})  "
              "[lowercased, punctuation removed; the official BigEarthNet.txt script gives ~2 points less, "
              "see src/export_authors_format.py]")

    # BBox: the paper (Tables 5/6) separates referring-point (a <point> inside the
    # target is given) from referring-LULC (language-only search). They score
    # dramatically differently, so report them separately instead of one mIoU.
    bbox_rows = [row for row in samples if row["type"] == "bounding box"]
    if miou is not None and bbox_rows:
        pt = [r for r in bbox_rows if "<point>" in r["prompt"]]
        no_pt = [r for r in bbox_rows if "<point>" not in r["prompt"]]
        print(f"  ref-exp detection mIoU: {miou:.2%} (n={len(bbox_pairs)}, overall)")
        def _report(name, rows):
            if not rows:
                print(f"    {name:<12} mIoU: n/a (n=0)")
                return
            m = mean_iou([(r["generated"], r["truth"]) for r in rows])
            acc = sum(1 for r in rows if r["correct"]) / len(rows)
            print(f"    {name:<12} mIoU: {m:.2%}  IoU@0.5: {acc:.2%}  (n={len(rows)})")
        _report("point", pt)
        _report("no-point", no_pt)
        print("    (paper Table 6 = point, Table 5 = referring-LULC; report separately)")
    elif miou is not None:
        print(f"  ref-exp detection mIoU: {miou:.2%} (n={len(bbox_pairs)})")
    print("=" * 60)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
