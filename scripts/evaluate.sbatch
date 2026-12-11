#!/bin/bash
#SBATCH --job-name=rs-internvl-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Evaluate an adapter on the BigEarthNet.txt held-out splits and print the paper
# metrics (binary/MCQ accuracy, captioning BLEU-4, referring-expression mIoU).
# Per-sample outputs: $RUNS_DIR/eval/eval_<task>_rs_<tag>_<run>_<timestamp>.jsonl (+ .meta.json).
#
# Usage (from the repository root):
#   sbatch scripts/evaluate.sbatch --checkpoint runs/centralized_captioning/centralized_model_captioning.pt --task captioning
#   sbatch scripts/evaluate.sbatch --checkpoint runs/fl_all_naive_r100_b16/checkpoints/FL_global_model_round-099.pt  # all 4 tasks
#   COUNTRIES=Finland sbatch scripts/evaluate.sbatch --checkpoint ... --task captioning
#   sbatch scripts/evaluate.sbatch --zero_shot --task mcq
#
# Options: --checkpoint PATH | --zero_shot, --task NAME (evaluate only this task type;
# default: all four), --splits (default bench), --max-tokens N (default 256),
# --repetition-penalty X, --no-repeat-ngram N.
# Environment: PER_TYPE (max samples per task; default 7000 = the full bench split,
# use e.g. 500 for a quick subsample), SCORE_MODE, COUNTRIES, RUN_NAME, OUT_DIR.
# Defaults = the settings used for all reported results (full bench, 256 new tokens).

set -euo pipefail
source scripts/common.sh
export OMP_NUM_THREADS=8

CHECKPOINT=""
ZERO_SHOT=false
TASK=""
SPLITS="bench"
MAX_NEW_TOKENS=256
PER_TYPE="${PER_TYPE:-7000}"
REPETITION_PENALTY=1.0
NO_REPEAT_NGRAM=0
while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint)          CHECKPOINT="${2:?}"; shift 2 ;;
    --checkpoint=*)        CHECKPOINT="${1#*=}"; shift ;;
    --zero_shot)           ZERO_SHOT=true; shift ;;
    --task)                TASK="${2:?}"; shift 2 ;;
    --task=*)              TASK="${1#*=}"; shift ;;
    --splits)              SPLITS="${2:?}"; shift 2 ;;
    --splits=*)            SPLITS="${1#*=}"; shift ;;
    --max-tokens)          MAX_NEW_TOKENS="${2:?}"; shift 2 ;;
    --repetition-penalty)  REPETITION_PENALTY="${2:?}"; shift 2 ;;
    --no-repeat-ngram)     NO_REPEAT_NGRAM="${2:?}"; shift 2 ;;
    *) echo "[warn] ignoring unknown argument '$1'" >&2; shift ;;
  esac
done

ARGS=()
if [ "$ZERO_SHOT" = true ]; then
  ARGS+=(--zero_shot)
elif [ -n "$CHECKPOINT" ]; then
  ARGS+=(--checkpoint "$CHECKPOINT")
else
  echo "[error] pass --checkpoint PATH or --zero_shot" >&2; exit 1
fi
case "$TASK" in
  "")             SCORE_MODE="${SCORE_MODE:-threshold}" ;;
  captioning)     SCORE_MODE="${SCORE_MODE:-bleu}" ;;
  binary|mcq|"bounding box") SCORE_MODE="${SCORE_MODE:-threshold}" ;;
  *) echo "[error] invalid --task '$TASK'" >&2; exit 1 ;;
esac
[ -n "$TASK" ] && ARGS+=(--only_type "$TASK")
[ -n "${COUNTRIES:-}" ] && ARGS+=(--countries "$COUNTRIES")
[ -n "${RUN_NAME:-}" ] && ARGS+=(--run_name "$RUN_NAME")
[ -n "${HF_PATH:-}" ] && ARGS+=(--hf_path "$HF_PATH")
OUT_DIR="${OUT_DIR:-$RUNS_DIR/eval}"
mkdir -p "$OUT_DIR"

echo "=== RS-InternVL evaluation ==="
echo "  Checkpoint:  ${CHECKPOINT:-<zero-shot>}"
echo "  Task:        ${TASK:-all four}   Splits: $SPLITS   Per type: $PER_TYPE   Max new tokens: $MAX_NEW_TOKENS"
echo "  Countries:   ${COUNTRIES:-all}"
echo "  Results in:  $OUT_DIR"

python src/run_heldout_eval.py \
  --model_name_or_path "$MODEL_PATH" \
  --splits "$SPLITS" \
  --per_type "$PER_TYPE" \
  --chunk_size 100 \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --repetition_penalty "$REPETITION_PENALTY" \
  --no_repeat_ngram_size "$NO_REPEAT_NGRAM" \
  --score_mode "$SCORE_MODE" \
  --out_dir "$OUT_DIR" \
  --s1_dir "$S1_DIR" \
  --s2_dir "$S2_DIR" \
  --s2_bands rs \
  --device cuda --use_bf16 \
  "${ARGS[@]}"
