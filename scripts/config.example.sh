# Site configuration, sourced by every script in scripts/.
# Copy to scripts/config.sh (git-ignored) and adapt the paths:
#   cp scripts/config.example.sh scripts/config.sh

# Python virtual environment with requirements.txt installed.
export VENV="$HOME/venvs/rs-internvl-fl"

# BigEarthNet v2.0 GeoTIFF directories and the BigEarthNet.txt annotations.
# HF_PATH may be a Hugging Face dataset id or a local copy of the dataset
# (a directory containing BigEarthNet.txt.parquet), e.g. made with
#   huggingface-cli download BIFOLD-BigEarthNetv2-0/BigEarthNet.txt --repo-type dataset --local-dir "$DATA_ROOT/bigearthnet-txt"
export DATA_ROOT="/path/to/BigEarthNet"
export S1_DIR="$DATA_ROOT/BigEarthNet-S1"
export S2_DIR="$DATA_ROOT/BigEarthNet-S2"
export HF_PATH="$DATA_ROOT/bigearthnet-txt"

# Base VLM and the BigEarthNet-pretrained ViTs: Hugging Face ids or local directories.
export MODEL_PATH="OpenGVLab/InternVL3-1B-hf"
export S1_VIT_PATH="BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s1-v0.2.0"
export S2_VIT_PATH="BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s2-v0.2.0"

# Where checkpoints, metrics and evaluation results are written.
export RUNS_DIR="$PWD/runs"

# Compute nodes without internet access: download the models and annotations
# beforehand (local paths above) and uncomment.
# export HF_HUB_OFFLINE=1

# Optional MLflow tracking + model registry (see README, "MLflow tracking").
# Keep the credentials OUT of this file: put them in a private file, e.g.
#   ~/.mlflow_credentials (chmod 600) containing
#     export MLFLOW_TRACKING_USERNAME=you@institution.eu
#     export MLFLOW_TRACKING_PASSWORD=...
# export MLFLOW_TRACKING_URI="https://mlflow.cloud.ai4eosc.eu"
# [ -f "$HOME/.mlflow_credentials" ] && source "$HOME/.mlflow_credentials"
# export MLFLOW_EXPERIMENT_NAME="rs-internvl-fl"
# export MLFLOW_MODEL_NAME="rs-internvl-fl-adapter"       # unset = no registration
# Compute nodes without internet access: track to a local file instead, view later with
#   mlflow ui --backend-store-uri "sqlite:///$RUNS_DIR/mlflow.db"
# export MLFLOW_TRACKING_URI="sqlite:///$RUNS_DIR/mlflow.db"
