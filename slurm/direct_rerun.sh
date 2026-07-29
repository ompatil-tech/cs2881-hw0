#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/%x_%j.log

set -u
module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0

DS=$1
echo "=== direct rerun, cap 512: $DS  $(date +%H:%M:%S) ==="
for ABL in clean jspace random; do
  OUT="results/${DS}_direct_${ABL}_cap512_L24-31.jsonl"
  echo ">>> $DS direct $ABL -> $OUT ($(date +%H:%M:%S))"
  python -u scripts/04_run_experiment.py \
    --dataset "$DS" --prompt direct --ablation "$ABL" \
    --lo 24 --hi 31 --n 100 --max_new 512 --out "$OUT"
done
echo "=== $DS direct rerun complete $(date +%H:%M:%S) ==="
