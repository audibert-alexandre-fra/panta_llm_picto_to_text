#!/bin/bash
#SBATCH --job-name=ExtractModel
#SBATCH --partition=archive         # partition qui peut accéder au STORE
#SBATCH --account=oou@cpu           # compte valide pour archive/cpu
#SBATCH --ntasks=1
#SBATCH --time=15:00:00
#SBATCH --output=%x_%j.out
# Supprime les locks bloquants

# Puis relance avec HF_TRANSFER et token
export HF_TOKEN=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
export HF_HUB_ENABLE_HF_TRANSFER=1

source .venv/bin/activate
cd src/llmtext2picto
huggingface-cli download openai/gpt-oss-120b --include "original/*" --local-dir ./models/gpt-oss-120b/