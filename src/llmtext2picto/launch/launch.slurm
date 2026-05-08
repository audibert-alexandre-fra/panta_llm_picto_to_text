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

set -x -e

echo "================ SLURM ================="
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

module purge
module load arch/a100
module load cuda/12.8.0
module load python/3.11.5

echo "================ MODULES ================="
module list

echo "================ GPU ================="
nvidia-smi

echo "================ GCC ================="
which gcc
gcc --version

echo "================ PYTHON BEFORE VENV ================="
which python
python --version || true

cd ..
source ../../.venv/bin/activate

echo "================ PYTHON AFTER VENV ================="
which python
python --version

echo "================ ENV ================="
echo "PATH=$PATH"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "CPATH=$CPATH"

export HF_HOME=/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

export TRITON_DEBUG=1
export TORCH_LOGS="+inductor"
export TORCHDYNAMO_VERBOSE=1

echo "================ PYTHON INCLUDE ================="
python - <<EOF
from sysconfig import get_paths
print(get_paths())
print("include =", get_paths()["include"])
EOF

echo "================ PYTHON.H ================="
find /usr/include -name Python.h 2>/dev/null || true

PY_INCLUDE=$(python - <<EOF
from sysconfig import get_paths
print(get_paths()["include"])
EOF
)

echo "PY_INCLUDE=$PY_INCLUDE"

ls -l $PY_INCLUDE || true
ls -l $PY_INCLUDE/Python.h || true

export CPATH=$PY_INCLUDE:$CPATH

echo "================ CUDA ================="
which nvcc || true
nvcc --version || true

echo "================ TORCH ================="
python - <<EOF
import torch
print("torch =", torch.__version__)
print("cuda =", torch.version.cuda)
print("cuda available =", torch.cuda.is_available())
print("device count =", torch.cuda.device_count())
print("device name =", torch.cuda.get_device_name(0))
EOF

echo "================ TRITON ================="
python - <<EOF
import triton
print("triton =", triton.__version__)
EOF

echo "================ LIBCUDA ================="
ldconfig -p | grep libcuda || true
find /usr -name "libcuda.so*" 2>/dev/null | head

echo "================ TEST ctypes ================="
python - <<EOF
import ctypes
ctypes.CDLL("libcuda.so.1")
print("libcuda OK")
EOF

echo "================ START ================="

srun python llm_text2picto.py \
    test.parquet \
    --model openai/gpt-oss-120b \
    --dataset_path gute_annotated_filtered.json \
    --do_rag \
    --num_shards 100 \
    --shard 0