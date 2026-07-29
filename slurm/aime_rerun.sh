#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/%x_%j.log

set -u
module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0

PROMPT=$1
CAP=$2
echo "=== AIME rerun prompt=$PROMPT cap=$CAP  $(date +%H:%M:%S) ==="
for ABL in clean jspace random; do
  OUT="results/aime_${PROMPT}_${ABL}_cap${CAP}_L24-31.jsonl"
  echo ">>> aime $PROMPT $ABL -> $OUT ($(date +%H:%M:%S))"
  python -u scripts/04_run_experiment.py \
    --dataset aime --prompt "$PROMPT" --ablation "$ABL" \
    --lo 24 --hi 31 --n 30 --max_new "$CAP" --out "$OUT"
done
echo "=== aime $PROMPT complete $(date +%H:%M:%S) ==="
