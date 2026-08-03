#!/bin/bash
#SBATCH --job-name=hw0_calib_k
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/%x_%j.log
set -u
module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0
python -u scripts/12_calibrate_k.py --lo 24 --hi 31 --target 0.515 \
  --out results/calibration_k.json
