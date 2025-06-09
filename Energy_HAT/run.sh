#!/bin/bash
#SBATCH --job-name=test_M2_on_diff_M1
#SBATCH --partition=gpuq
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1 
##SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=50
# /!\ Caution, "multithread" in Slurm vocabulary refers to hyperthreading.
#SBATCH --hint=nomultithread         # hyperthreading is deactivated
#SBATCH --time=300:00:00 
#SBATCH --output=test_M2_on_diff_M1_%j.out
#SBATCH --error=test_M2_on_diff_M1_%j.out

# source activate base
source /home/echen/anaconda3/etc/profile.d/conda.sh
export CONDA_OVERRIDE_CUDA=11.3
conda activate predict_HAT

# Cleans out the modules loaded in interactive and inherited by default 
module purge

# Loading of modules
#module load ...

# Echo of launched commands
set -x

# Code execution
# DO NOT RUN MULTIPLE SCRIPTS AT THE SAME TIME!
for random_state in 0 1 2 3 4; do
    for hidden_size in $(seq 100 100 2000); do
        # run with the best hyperparams found when h=1200.
        python -u hidden.py --dataset in_house --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset omega --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset omega_exp --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset hong --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset omega_bietti_hong --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset tantillo --chk_path_hidden $hidden_size --random_state $random_state

        python -u hidden.py --dataset rmechdb --chk_path_hidden $hidden_size --random_state $random_state

        python -u desc.py --hidden_size_M1 $hidden_size --random_state $random_state
    done
done


nvidia-smi

