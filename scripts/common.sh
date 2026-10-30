# Shared setup for the SLURM scripts: run from the repository root (sbatch keeps the
# submit directory), load scripts/config.sh and activate the virtual environment.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_DIR"
CONFIG="${CONFIG:-scripts/config.sh}"
if [ ! -f "$CONFIG" ]; then
  echo "[error] $CONFIG not found. Run from the repository root after: cp scripts/config.example.sh scripts/config.sh" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$CONFIG"
# shellcheck source=/dev/null
source "$VENV/bin/activate"
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RUNS_DIR" logs
