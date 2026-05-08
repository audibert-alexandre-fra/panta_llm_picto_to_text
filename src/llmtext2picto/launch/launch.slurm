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
module load cuda/12.8.0
module load python/3.11.5

export CPATH=/gpfslocalsup/pub/anaconda-py3/2023.09/envs/python-3.11.5/include/python3.11:$CPATH
export HF_HOME=/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TIKTOKEN_ENCODINGS_BASE=$HOME/tiktoken_encodings
export XDG_CACHE_HOME=$HOME/.cache

cd ..
source ../../.venv/bin/activate

srun python llm_text2picto.py test.parquet --model openai/gpt-oss-120b --dataset_path gute_annotated_filtered.json --do_rag --num_shards 100 --shard 0