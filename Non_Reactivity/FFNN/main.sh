#!/bin/bash
#SBATCH --job-name=3rd_surrogate
#SBATCH --partition=gpuq
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1 
##SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
# /!\ Caution, "multithread" in Slurm vocabulary refers to hyperthreading.
#SBATCH --hint=nomultithread         # hyperthreading is deactivated
#SBATCH --time=300:00:00 
#SBATCH --output=3rd_surrogate_%j.out
#SBATCH --error=3rd_surrogate_%j.out

# source activate base
source /home/echen/anaconda3/etc/profile.d/conda.sh
# export CONDA_OVERRIDE_CUDA=11.3
conda activate 3rd_surrogate

# Cleans out the modules loaded in interactive and inherited by default 
module purge

# Echo of launched commands
set -x



source config.sh

bash clear.sh

if [ "$hidden_desc" = "desc" ]; then
    bash desc_mol.sh
elif [ "$hidden_desc" = "hidden" ]; then
    bash hidden_mol.sh
else
    echo "hidden_desc error"
    exit 1
fi

for random_state in 0 1 2 3 4; do
    for label in "${labels[@]}"
    do
        echo $random_state
        echo $label
        bash run_ffnn.sh "$label" "$random_state"
    done
done

# bash clear.sh