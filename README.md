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
  captioning BLEU-4 and referring-expression mIoU, optionally per country. Predictions can be
  exported to the format of the official BigEarthNet.txt evaluation scripts.

## How the federated run is kept comparable to the centralized one

| | Centralized | Federated (4 clients) |
|---|---|---|
| Data | train + validation, 1 epoch | same pool, partitioned by country; each client trains one disjoint slice per round, so every sample is seen exactly once over all rounds |
| Batch per optimizer step | 16 (4 GPUs x 4) | 16 on every client |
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
  export_authors_format.py  convert evaluation JSONL to the official scripts' input format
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

**Federated** (one client per GPU, 20 rounds by default):

```bash
ROUNDS=100 sbatch scripts/train_federated.sbatch               # multi-task, FedAvg
sbatch scripts/train_federated.sbatch --task captioning
AGGREGATOR=hlora sbatch scripts/train_federated.sbatch --task captioning
MAX_STEPS=20 ROUNDS=2 sbatch scripts/train_federated.sbatch    # smoke test
```

The global adapter of every round is written to
`runs/fl_<task>_<aggregator>_r<rounds>_b<batch>/checkpoints/FL_global_model_round-NNN.pt`, together with
`partition.json` (which client owns which countries). Per-client metrics are in
`runs/<run>/metrics/`. Resubmitting the same command resumes from the last round. On resume the
adapter and the position in the learning-rate schedule are restored, but the clients' Adam
moments start from zero again.

**Choosing the number of rounds.** Each client splits its data into `ROUNDS` slices, so
fewer rounds means more local training between two averaging steps. What matters is
that number of local steps (printed as `steps_per_round` in the `[lr-schedule]` log
line), not the number of rounds itself. For the single tasks, 20 rounds gave about
300-2,100 steps per round (depending on task and client) and worked well. The multi-task
data is the union of all four tasks: with 20 rounds each client trained 5,000-7,000 steps
per round, the clients drifted apart and results dropped sharply (captioning BLEU-4 19.9
instead of 41.2). With `ROUNDS=100` (about 1,000-1,400 steps per round) on the same data,
the problem disappeared. Each client steps with a batch of 16 by default; on smaller GPUs
use `PER_DEVICE_TRAIN_BATCH_SIZE=4 GRAD_ACCUM=4`.

**Evaluation** (1 GPU):

```bash
sbatch scripts/evaluate.sbatch --task captioning \
    --checkpoint runs/centralized_captioning/centralized_model_captioning.pt
sbatch scripts/evaluate.sbatch \
    --checkpoint runs/fl_all_naive_r100_b16/checkpoints/FL_global_model_round-099.pt    # all four tasks
COUNTRIES=Portugal sbatch scripts/evaluate.sbatch --task captioning --checkpoint ...
```

The log ends with the paper metrics. Per-sample predictions are saved as
`runs/eval/eval_<task>_rs_<tag>_<run>_<timestamp>.jsonl` with a `.meta.json` recording the
checkpoint and settings. By default the whole `bench` split is evaluated (15,029 samples)
with up to 256 new tokens, the settings used for all our results. For a quick check, set
`PER_TYPE=500` (samples per task). Fewer new tokens cut captions short and lower BLEU-4.

**Official metrics.** The BLEU-4 printed by `evaluate.sbatch` lowercases and removes
punctuation, which gives about 2 points more than the official BigEarthNet.txt script
(case and punctuation kept, whitespace tokens, NLTK corpus BLEU). Binary/MCQ accuracy and
detection mIoU gave identical numbers with the official scripts on all our predictions; our
answer parsing is more lenient, so the two can differ for malformed outputs (e.g. a binary
answer that does not start with yes/no). To report numbers comparable to the
paper, convert the predictions and run the official evaluation code from
[BigEarthNet.txt-Code](https://github.com/rsim-tu-berlin/BigEarthNet.txt-Code)
(`Bench/eval`), which also computes ROUGE-L, METEOR, CIDEr and BERTScore:

```bash
python src/export_authors_format.py runs/eval/eval_captioning_rs_*.jsonl   # writes *.authors.json
cd /path/to/BigEarthNet.txt-Code/Bench/eval
python eval_captioning.py --input /path/to/eval_captioning_rs_<...>.authors.json
```

**Merging adapters** (CPU):

```bash
python src/merge_adapters.py --method svd --rank 32 \
    --inputs bin.pt mcq.pt cap.pt bbox.pt --names binary,mcq,captioning,bbox --out merged.pt
```

**Tests** (CPU, no downloads):

```bash
pytest tests
```

## Results

Held-out `bench` split (15,029 samples), one training run each, scored with the official
BigEarthNet.txt evaluation protocol. Federated: 4 clients with whole countries each.

| | Paper (arXiv v3) | Centralized, per task | Federated, per task | Centralized, multi-task | Federated, multi-task |
|---|---|---|---|---|---|
| Binary accuracy | 73.29 | 77.32 | 73.91 | 78.91 | 76.01 |
| MCQ accuracy | 65.84 | 78.32 | 72.38 | 79.55 | 75.19 |
| Captioning BLEU-4 | 34.04 | 42.22 | 38.28 | 44.64 | 41.19 |
| Detection mIoU | 52.41 | 56.56 | 48.77 | 55.97 | 48.82 |

Commands: per task `sbatch --array=0-3 scripts/train_centralized.sbatch --array_mode` and
`sbatch scripts/train_federated.sbatch --task <task>` (20 rounds); multi-task
`sbatch scripts/train_centralized.sbatch` and `ROUNDS=100 sbatch scripts/train_federated.sbatch`.

Differences to the original implementation
([BigEarthNet.txt-Code](https://github.com/rsim-tu-berlin/BigEarthNet.txt-Code)) that we are
aware of: the Transformers-native `InternVL3-1B-hf` instead of the remote-code `InternVL3-1B`;
the loss covers the whole sequence (prompt, RGB image tokens and answer; the prepended
Sentinel-1/2 positions are excluded), not only the answer; one
detection model for both detection subtasks instead of two; AdamW without weight decay;
learning rate schedule from and to 0 instead of 1e-6; the final adapter after one epoch instead
of the checkpoint with the lowest validation loss; sensor inputs clipped to +-2 standard
deviations; RGB contrast-stretched per image; Sentinel-1/2 tokens placed before the prompt
instead of inside the image block (same number of tokens); Sentinel-1/2 ViT features with
positional embeddings; the 10 Sentinel-2 bands are passed to the pretrained Sentinel-2 ViT in
the order B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12, while the BigEarthNet convention
(ConfigILM, also used by the authors) is B02-B07, B08, B8A, B11, B12; at most 256 new tokens
instead of 2048.

## Acknowledgements

- BigEarthNet.txt: dataset, benchmark and the RS-InternVL architecture (arXiv:2603.29630).
- The federated client, aggregators and LoRA helpers started from the NVFlare
  LoRA fine-tuning example https://github.com/NVIDIA/NVFlare/tree/main/examples/advanced/medgemma
  (Apache-2.0); the files derived from it keep their license header.
- Experiments were run on the HoreKa 2 and HAICORE clusters at KIT.

## License

Apache License 2.0, see [LICENSE](LICENSE). Files derived from the NVIDIA FLARE example keep
their original Apache-2.0 headers. The BigEarthNet data and the pretrained models have their own
licenses (BigEarthNet v2.0: CDLA-Permissive-1.0).
