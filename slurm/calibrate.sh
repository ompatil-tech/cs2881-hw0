#!/bin/bash
#SBATCH --job-name=hw0_calibrate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/oscar/home/%u/cs2881-hw0/slurm/hw0_calibrate_%j.log

module load python cuda
source /oscar/scratch/$USER/hw0_env/bin/activate
export HF_HOME=/oscar/scratch/$USER/hf_cache
cd ~/cs2881-hw0
python -u scripts/02_calibrate_bands.py --out results/calibration_late.json
