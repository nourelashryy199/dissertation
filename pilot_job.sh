#!/bin/bash
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --job-name=legalbench-pilot
#SBATCH --output=pilot_%j.out
#SBATCH --error=pilot_%j.err

# Adjust the module name below to whatever Stanage actually provides --
# check with `module avail python` or `module avail Anaconda` first.
module load Anaconda3/2024.02-1

source venv/bin/activate
python run_experiment.py --pilot
