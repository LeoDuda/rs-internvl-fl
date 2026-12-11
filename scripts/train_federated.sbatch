#!/bin/bash
#SBATCH --job-name=rs-internvl-fl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Federated RS-InternVL LoRA fine-tuning with NVFlare (simulator, one client per GPU).
# Clients get whole countries (non-IID). Each client splits its data into ROUNDS
# disjoint slices and trains one slice per round, so the federation sees every sample
# exactly once, like the one-epoch centralized baseline. Same LoRA recipe and optimizer
# as scripts/train_centralized.sbatch; every client steps with a batch of 16, the same
# batch per optimizer step as the centralized run (4 GPUs x 4).
# Resumes from the latest round checkpoint when resubmitted with the same RUN_NAME.
#
# Choosing ROUNDS: what matters is how many steps each client trains between two
# averaging steps (steps_per_round in the "[lr-schedule]" log line), not the number of
# rounds itself. Up to about 2,000 worked well; 5,000-7,000 made the clients drift apart.
# 20 rounds is fine for a single task (about 300-2,100 steps per round, depending on the
# task and client). For the multi-task model we used ROUNDS=100 (about 1,000-1,400).
#
# Add your cluster's options on the command line, e.g. -A <account> -p <partition>.
#
# Usage (from the repository root):
#   ROUNDS=100 sbatch scripts/train_federated.sbatch             # multi-task, FedAvg
#   sbatch scripts/train_federated.sbatch --task captioning
#   AGGREGATOR=hlora sbatch scripts/train_federated.sbatch --task captioning
#   MAX_STEPS=20 ROUNDS=2 sbatch scripts/train_federated.sbatch  # smoke test
#
# Optional environment variables: NGPUS (= number of clients), ROUNDS (20),
# AGGREGATOR (naive|hlora), LR_SCHEDULE (global_cosine|constant|sawtooth),
# RESET_OPT_STATE (auto|always|never), PARTITION (country|season|climate_zone),
# PER_DEVICE_TRAIN_BATCH_SIZE (16), GRAD_ACCUM (1), MAX_STEPS, SAMPLES, RUN_NAME.

set -euo pipefail
source scripts/common.sh
export OMP_NUM_THREADS=4

NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-4}}"
N_CLIENTS="$NGPUS"
ROUNDS="${ROUNDS:-20}"
GLOBAL_LORA_RANK=8
LEARNING_RATE=1e-4
AGGREGATOR="${AGGREGATOR:-naive}"            # naive = avg(B)·avg(A); hlora = avg(B·A) re-factorized
LR_SCHEDULE="${LR_SCHEDULE:-global_cosine}"  # one cosine over all rounds, persistent AdamW per client
RESET_OPT_STATE="${RESET_OPT_STATE:-auto}"   # auto = clear Adam state each round only for hlora
PARTITION="${PARTITION:-country}"
SAMPLES="${SAMPLES:-0}"                      # 0 = all annotation rows
PER_DEVICE_BS="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"   # batch per client step; smaller GPUs: 4 with GRAD_ACCUM=4
GRAD_ACCUM="${GRAD_ACCUM:-1}"

TASK="${TASK:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --task=*) TASK="${1#*=}"; shift ;;
    --task)   TASK="${2:?--task needs a value}"; shift 2 ;;
    *) echo "[warn] ignoring unknown argument '$1'" >&2; shift ;;
  esac
done
TASK_TAG="${TASK// /_}"
# The run name carries the settings that change the training, so a run with other settings
# never resumes from this one. Set RUN_NAME explicitly for anything else you vary.
RUN_NAME="${RUN_NAME:-fl_${TASK_TAG:-all}_${AGGREGATOR}_r${ROUNDS}_b$((PER_DEVICE_BS * GRAD_ACCUM))}"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"

ARGS=()
[ -n "$TASK" ] && ARGS+=(--task "$TASK")
[ -n "${HF_PATH:-}" ] && ARGS+=(--hf_path "$HF_PATH")
[ -n "${MAX_STEPS:-}" ] && ARGS+=(--max_steps "$MAX_STEPS")
if [ -f "$CHECKPOINT_DIR/round_state.json" ]; then
  ARGS+=(--resume)
  echo "[info] checkpoint found -> resuming from $CHECKPOINT_DIR/round_state.json"
fi

# NVFlare validates --gpu_config against the physical GPU indices, which breaks on
# MIG slices; this idempotent patch makes it accept the devices SLURM assigned.
python scripts/patch_nvflare_mig.py

# One device per client: SLURM's CUDA_VISIBLE_DEVICES, else MIG UUIDs, else 0..N-1.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_CONFIG="$CUDA_VISIBLE_DEVICES"
else
  GPU_CONFIG="$(nvidia-smi -L 2>/dev/null | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p' | head -n "$NGPUS" | paste -sd, - || true)"
  [ -z "$GPU_CONFIG" ] && GPU_CONFIG="$(seq -s, 0 $((NGPUS - 1)))"
fi

echo "=== RS-InternVL federated training (NVFlare simulator) ==="
echo "  Task:        ${TASK:-all (multi-task)}"
echo "  Clients:     $N_CLIENTS (partition: $PARTITION), rounds: $ROUNDS"
echo "  Aggregator:  $AGGREGATOR, LR: $LEARNING_RATE ($LR_SCHEDULE), optimizer reset: $RESET_OPT_STATE"
echo "  Batch:       $PER_DEVICE_BS x grad_accum $GRAD_ACCUM per client (effective $((N_CLIENTS * PER_DEVICE_BS * GRAD_ACCUM)))"
echo "  Run dir:     $RUN_DIR"
echo "  Devices:     $GPU_CONFIG"

python src/job.py \
  --job_name "$RUN_NAME" \
  --n_clients "$N_CLIENTS" \
  --num_rounds "$ROUNDS" \
  --partition "$PARTITION" \
  --samples "$SAMPLES" \
  --validation_size_per_client 25 \
  --global_lora_rank "$GLOBAL_LORA_RANK" \
  --aggregator "$AGGREGATOR" \
  --reset_optimizer_state "$RESET_OPT_STATE" \
  --model_name_or_path "$MODEL_PATH" \
  --learning_rate "$LEARNING_RATE" \
  --lr_schedule "$LR_SCHEDULE" \
  --per_device_train_batch_size "$PER_DEVICE_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --dataloader_num_workers 2 \
  --s1_dir "$S1_DIR" \
  --s2_dir "$S2_DIR" \
  --s2_bands rs \
  --splits train,validation \
  --img_size 120 \
  --seed 42 \
  --workspace "$RUN_DIR/workspace" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --metrics_dir "$RUN_DIR/metrics" \
  --device cuda --use_bf16 --gradient_checkpointing \
  --client_stall_timeout 43200 \
  --client_wait_timeout 43200 \
  --server_round_timeout 43200 \
  --gpu_config "$GPU_CONFIG" \
  ${ARGS[@]+"${ARGS[@]}"}

echo "Global adapters: $CHECKPOINT_DIR/FL_global_model_round-*.pt"
