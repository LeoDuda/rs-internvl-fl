#!/bin/bash
#SBATCH --job-name=rs-internvl-central
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Centralized RS-InternVL LoRA fine-tuning (paper recipe, BigEarthNet.txt Sec. 4.2):
# LoRA r=8 / alpha=32 / dropout=0.1 on the LLM, AdamW, LR 1e-4 with 1% warmup and
# cosine decay, train+validation splits, 1 epoch, effective batch 16, bf16.
# Multi-GPU through accelerate. Resumes automatically from the newest complete
# checkpoint in the output directory, so just resubmit after a time limit.
#
# Add your cluster's options on the command line, e.g. -A <account> -p <partition>.
#
# Usage (from the repository root):
#   sbatch scripts/train_centralized.sbatch                      # multi-task
#   sbatch scripts/train_centralized.sbatch --task captioning    # one task
#   sbatch --array=0-3 scripts/train_centralized.sbatch --array_mode   # 4 per-task runs
#   sbatch scripts/train_centralized.sbatch --dry_run            # 50-step smoke test
#   COUNTRIES=Portugal sbatch scripts/train_centralized.sbatch   # single-site baseline
#   NGPUS=1 sbatch --gres=gpu:1 scripts/train_centralized.sbatch # fewer GPUs, same effective batch
#
# Optional environment variables: NGPUS, PER_DEVICE_BATCH, OUTPUT_DIR, COUNTRIES,
# MAX_STEPS, SAMPLE_CAP, WARMUP_STEPS, SENSOR_SCALE, BALANCE_KEY, BALANCE_POWER, BALANCE_SEED.

set -euo pipefail
source scripts/common.sh
export OMP_NUM_THREADS=8

NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-4}}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-$((16 / NGPUS))}"   # keep the effective batch at 16
GRAD_ACCUM=1
LORA_RANK=8
LEARNING_RATE=1e-4
DATALOADER_WORKERS="${DATALOADER_WORKERS:-8}"
COUNTRIES="${COUNTRIES:-}"

DRY_RUN=false
ARRAY_MODE=false
TASK="${TASK:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry_run)    DRY_RUN=true; shift ;;
    --array_mode) ARRAY_MODE=true; shift ;;
    --task=*)     TASK="${1#*=}"; shift ;;
    --task)       TASK="${2:?--task needs a value}"; shift 2 ;;
    *) echo "[warn] ignoring unknown argument '$1'" >&2; shift ;;
  esac
done
if [ "$ARRAY_MODE" = true ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  TASKS=("binary" "mcq" "captioning" "bounding box")
  TASK="${TASKS[$SLURM_ARRAY_TASK_ID]}"
fi
case "$TASK" in
  ""|binary|mcq|captioning|"bounding box") ;;
  *) echo "[error] invalid --task '$TASK' (binary, mcq, captioning, 'bounding box')" >&2; exit 1 ;;
esac
TASK_TAG="${TASK// /_}"

RUN_NAME="centralized_${TASK_TAG:-all}${COUNTRIES:+_${COUNTRIES//,/-}}"
ARGS=()
if [ "$DRY_RUN" = true ]; then
  RUN_NAME="${RUN_NAME}_dryrun"
  ARGS+=(--max_steps 50 --sample_cap 500 --eval_steps 10)
else
  ARGS+=(--sample_cap "${SAMPLE_CAP:-0}" --eval_steps 1000)
  [ -n "${MAX_STEPS:-}" ] && ARGS+=(--max_steps "$MAX_STEPS")
fi
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_DIR/$RUN_NAME}"
[ -n "$TASK" ] && ARGS+=(--task "$TASK")
[ -n "$COUNTRIES" ] && ARGS+=(--countries "$COUNTRIES")
[ -n "${HF_PATH:-}" ] && ARGS+=(--hf_path "$HF_PATH")
[ -n "${WARMUP_STEPS:-}" ] && ARGS+=(--warmup_steps "$WARMUP_STEPS")
if [ -n "${BALANCE_KEY:-}" ]; then
  ARGS+=(--balance_key "$BALANCE_KEY" --balance_power "${BALANCE_POWER:-0.5}")
  [ -n "${BALANCE_SEED:-}" ] && ARGS+=(--balance_seed "$BALANCE_SEED")
fi

echo "=== RS-InternVL centralized training ==="
echo "  Task:        ${TASK:-all (multi-task)}"
echo "  Countries:   ${COUNTRIES:-all}"
echo "  GPUs:        $NGPUS x batch $PER_DEVICE_BATCH (effective $((NGPUS * PER_DEVICE_BATCH * GRAD_ACCUM)))"
echo "  LoRA:        r=$LORA_RANK alpha=32 dropout=0.1, LR $LEARNING_RATE"
echo "  Output:      $OUTPUT_DIR"
echo "  Dry run:     $DRY_RUN"

ACCELERATE_CONFIG="$(mktemp)"
trap 'rm -f "$ACCELERATE_CONFIG"' EXIT
cat > "$ACCELERATE_CONFIG" <<ACC
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
mixed_precision: bf16
num_processes: $NGPUS
num_machines: 1
ACC

accelerate launch --config_file "$ACCELERATE_CONFIG" --num_processes "$NGPUS" \
  src/train_centralized.py \
  --s1_dir "$S1_DIR" \
  --s2_dir "$S2_DIR" \
  --model_name_or_path "$MODEL_PATH" \
  --splits train,validation \
  --s2_bands rs \
  --img_size 120 \
  --lora_rank "$LORA_RANK" \
  --validation_size 200 \
  --num_train_epochs 1 \
  --per_device_train_batch_size "$PER_DEVICE_BATCH" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate "$LEARNING_RATE" \
  --logging_steps 10 \
  --dataloader_num_workers "$DATALOADER_WORKERS" \
  --output_dir "$OUTPUT_DIR" \
  --device cuda --use_bf16 --gradient_checkpointing \
  --sensor_scale "${SENSOR_SCALE:-1.0}" \
  ${ARGS[@]+"${ARGS[@]}"}

echo "Adapter: $OUTPUT_DIR/centralized_model_${TASK_TAG:-all}.pt"
