#!/bin/bash
#SBATCH --job-name=First_Training_STT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=./logs_slurm/test_%j.out
#SBATCH --error=./logs_slurm/test_%j.err
#SBATCH --account=oou@a100
#SBATCH --constraint=a100

module purge
module load arch/a100
module load cuda/12.1
module load python/3.11.5

set -x -e

cd ..
source ../../.venv/bin/activate

export HF_HOME=/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

export TRITON_DEBUG=1
export TORCH_LOGS="+inductor"

srun python llm_text2picto.py \
    test.parquet \
    --model openai/gpt-oss-120b \
    --dataset_path gute_annotated_filtered.json \
    --do_rag \
    --num_shards 100 \
    --shard 0