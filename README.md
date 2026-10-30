# Federated fine-tuning of RS-InternVL on BigEarthNet.txt

Code for fine-tuning a multi-sensor vision-language model on
[BigEarthNet.txt](https://arxiv.org/abs/2603.29630), centrally and with federated
learning ([NVIDIA FLARE](https://github.com/NVIDIA/NVFlare)), under matched training budgets.

- **Model (RS-InternVL).** A re-implementation of the model from the BigEarthNet.txt
  paper (Section 4.2): InternVL3-1B plus two frozen BigEarthNet-pretrained ViTs for
  Sentinel-1 (radar) and Sentinel-2 (multispectral) with trainable linear projections.
  LoRA (r=8, alpha=32, dropout=0.1) is applied to the LLM only.
- **Tasks.** Binary VQA, multiple-choice VQA, captioning and referring-expression
  detection (bounding boxes), trained per task or as one multi-task model.
- **Centralized baseline.** One model on all data (or on a subset of countries, e.g. a
  single-site "local-only" baseline).
- **Federated.** FedAvg in the NVFlare simulator with non-IID clients (whole countries per
  client). Only the adapter is exchanged (LoRA factors + S1/S2 projections, ~26 MB per round).
  Aggregation: plain factor averaging or HLoRA.
- **Evaluation.** The paper metrics on the held-out `bench` split: binary/MCQ accuracy,
  captioning BLEU-4 and referring-expression mIoU, optionally per country.

## How the federated run is kept comparable to the centralized one

| | Centralized | Federated (4 clients) |
|---|---|---|
| Data | train + validation, 1 epoch | same pool, partitioned by country; each client trains one disjoint slice per round, so every sample is seen exactly once over all rounds |
| Effective batch | 4 GPUs x 4 | 4 clients x 4 |
| Optimizer | AdamW (HF `adamw_torch`, weight decay 0), LR 1e-4 | identical; one persistent optimizer per client |
| LR schedule | 1% warmup, cosine decay over the run | one global cosine over all rounds (no per-round restarts) |
| Adapter | LoRA r=8 on the LLM + S1/S2 projections | identical, averaged every round |

With `--aggregator hlora`, the clients' Adam state is reset every round
(`--reset_optimizer_state auto`), because the SVD re-factorization rotates the LoRA basis.

## Repository layout

```
src/
  rs_internvl.py        RS-InternVL model (S1/S2 ViT branches, token fusion, generate)
  model.py              model construction, adapter state helpers, NVFlare server model
  data_loader.py        BigEarthNet.txt annotations + GeoTIFF / LMDB image loading
  ben_data_utils.py     sample -> training record, lazy dataset, client partitioning
  trainer_utils.py      SFTTrainer that skips steps with non-finite gradients
  train_centralized.py  centralized training (accelerate, auto-resume)
  job.py                federated job (partitioning, NVFlare FedAvg recipe, resume)
  client.py             federated client (disjoint slices, global cosine LR)
  custom_aggregators.py naive and HLoRA LoRA aggregation
  lora_utils.py         LoRA key helpers
  checkpointing.py      per-round global checkpoints + resume state
  eval_utils.py         generation, answer parsing, BLEU-4, IoU
  run_heldout_eval.py   benchmark evaluation (paper metrics, JSONL + provenance)
  merge_adapters.py     merge several adapters (factor average or SVD of the updates)
scripts/
  config.example.sh     paths (copy to scripts/config.sh)
  train_centralized.sbatch, train_federated.sbatch, evaluate.sbatch   SLURM jobs
  patch_nvflare_mig.py  lets the NVFlare simulator use MIG GPU slices
tests/                  CPU tests with mock modules (no downloads)
```

## Setup

```bash
python -m venv ~/venvs/rs-internvl-fl && source ~/venvs/rs-internvl-fl/bin/activate
pip install -r requirements.txt     # pinned versions used for the experiments (torch wheel for CUDA 13)
cp scripts/config.example.sh scripts/config.sh                           # then edit the paths
```

**Data.** You need the BigEarthNet v2.0 Sentinel-1 and Sentinel-2 GeoTIFFs
(`BigEarthNet-S1/`, `BigEarthNet-S2/`, available from [bigearth.net](https://bigearth.net/))
and the BigEarthNet.txt annotations (`BIFOLD-BigEarthNetv2-0/BigEarthNet.txt` on the
Hugging Face Hub). Images are read on the fly; nothing is preprocessed or copied.

**Models.** `OpenGVLab/InternVL3-1B-hf` and the BigEarthNet ViTs
`BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-{s1,s2}-v0.2.0` are downloaded from the
Hugging Face Hub, or loaded from local directories set in `scripts/config.sh`. If your
compute nodes have no internet access, download everything on a login node and set
`HF_HUB_OFFLINE=1`.

## Running

All scripts are submitted from the repository root. The `#SBATCH` headers only request
generic resources (one node, 4 GPUs for training, 1 for evaluation); add your cluster's
account, partition and constraints on the command line, e.g.
`sbatch -A <account> -p <partition> scripts/train_centralized.sbatch`. Some clusters
also need `--mem=0` (all node memory) for training.

**Centralized** (4 GPUs):

```bash
sbatch scripts/train_centralized.sbatch                        # multi-task
sbatch scripts/train_centralized.sbatch --task captioning      # a single task
sbatch --array=0-3 scripts/train_centralized.sbatch --array_mode   # all four tasks separately
COUNTRIES=Finland sbatch scripts/train_centralized.sbatch --task captioning   # local-only baseline
sbatch scripts/train_centralized.sbatch --dry_run              # 50-step smoke test
```

The adapter is written to `runs/centralized_<task>[_<countries>]/centralized_model_<task>.pt`.
If the job hits the time limit, resubmit the same command: training resumes from the
newest complete `checkpoint-N`.

**Federated** (one client per GPU, 20 rounds):

```bash
sbatch scripts/train_federated.sbatch                          # multi-task, FedAvg
sbatch scripts/train_federated.sbatch --task captioning
AGGREGATOR=hlora sbatch scripts/train_federated.sbatch --task captioning
MAX_STEPS=20 ROUNDS=2 sbatch scripts/train_federated.sbatch    # smoke test
```

The global adapter of every round is written to
`runs/fl_<task>_<aggregator>/checkpoints/FL_global_model_round-NNN.pt`, together with
`partition.json` (which client owns which countries). Per-client metrics are in
`runs/<run>/metrics/`. Resubmitting the same command resumes from the last round.

**Evaluation** (1 GPU):

```bash
sbatch scripts/evaluate.sbatch --task captioning \
    --checkpoint runs/centralized_captioning/centralized_model_captioning.pt
sbatch scripts/evaluate.sbatch \
    --checkpoint runs/fl_all_naive/checkpoints/FL_global_model_round-019.pt    # all four tasks
COUNTRIES=Portugal sbatch scripts/evaluate.sbatch --task captioning --checkpoint ...
```

The log ends with the paper metrics. Per-sample predictions are saved as
`runs/eval/eval_<task>_rs_<tag>_<run>_<timestamp>.jsonl` with a `.meta.json` recording the
checkpoint and settings. By default 500 samples per task are drawn from `bench`;
set `PER_TYPE` to change that.

**Merging adapters** (CPU):

```bash
python src/merge_adapters.py --method svd --rank 32 \
    --inputs bin.pt mcq.pt cap.pt bbox.pt --names binary,mcq,captioning,bbox --out merged.pt
```

**Tests** (CPU, no downloads):

```bash
pytest tests
```

## Acknowledgements

- BigEarthNet.txt: dataset, benchmark and the RS-InternVL architecture (arXiv:2603.29630).
- The federated client, aggregators and LoRA helpers started from the NVFlare
  LoRA fine-tuning example (Apache-2.0); the files derived from it keep their license header.
- Experiments were run on the HoreKa and HAICORE clusters at KIT.

## License

TODO
