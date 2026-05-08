#!/bin/bash
#SBATCH --job-name=ExtractModel
#SBATCH --partition=archive         # partition qui peut accéder au STORE
#SBATCH --account=oou@cpu           # compte valide pour archive/cpu
#SBATCH --ntasks=1
#SBATCH --time=15:00:00
#SBATCH --output=%x_%j.out
# Supprime les locks bloquants

source .venv/bin/activate
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='openai/gpt-oss-120b',
    cache_dir='/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/hub'
)
"