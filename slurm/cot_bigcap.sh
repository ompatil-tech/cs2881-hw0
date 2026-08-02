#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/%x_%j.log
set -u
module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0
DS=$1; shift
echo "=== $DS CoT cap2048 L29-34  $(date +%H:%M:%S) ==="
for ABL in "$@"; do
  OUT="results/${DS}_cot_${ABL}_cap2048_L29-34.jsonl"
  echo ">>> $DS cot $ABL -> $OUT ($(date +%H:%M:%S))"
  python -u scripts/04_run_experiment.py --dataset "$DS" --prompt cot \
    --ablation "$ABL" --lo 29 --hi 34 --n 100 --max_new 2048 --out "$OUT"
done
echo "=== done $(date +%H:%M:%S) ==="
