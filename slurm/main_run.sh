#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/%x_%j.log

set -u
module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0

DS=$1
LO=${2:-24}
HI=${3:-31}
case $DS in
  gsm8k)   N=100 ;;
  math500) N=100 ;;
  aime)    N=30  ;;
esac

echo "=== dataset=$DS n=$N band=L$LO-$HI start $(date +%H:%M:%S) ==="
for PROMPT in direct cot; do
  for ABL in clean jspace random; do
    OUT="results/${DS}_${PROMPT}_${ABL}_L${LO}-${HI}.jsonl"
    echo ">>> $DS $PROMPT $ABL -> $OUT  ($(date +%H:%M:%S))"
    python -u scripts/04_run_experiment.py \
      --dataset "$DS" --prompt "$PROMPT" --ablation "$ABL" \
      --lo "$LO" --hi "$HI" --n "$N" --out "$OUT"
  done
done
echo "=== $DS complete $(date +%H:%M:%S) ==="
