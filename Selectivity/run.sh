#!/bin/bash
#SBATCH --job-name=Another_Surrogate_Hidden
#SBATCH --partition=gpuq
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1 
##SBATCH --gres=gpu:1  # 申请 GPU
#SBATCH --cpus-per-task=50
# /!\ Caution, "multithread" in Slurm vocabulary refers to hyperthreading.
#SBATCH --hint=nomultithread         # hyperthreading is deactivated
#SBATCH --time=300:00:00 
#SBATCH --output=Another_Surrogate_Hidden_%j.out
#SBATCH --error=Another_Surrogate_Hidden_%j.out

# If your GPU cuda version doesn't support the code, please hide the GPU:
export CUDA_VISIBLE_DEVICES=""

# source activate base
source /home/echen/anaconda3/etc/profile.d/conda.sh
# export CONDA_OVERRIDE_CUDA=11.3
conda activate chemprop

# Cleans out the modules loaded in interactive and inherited by default 
module purge

# Loading of modules
#module load ...

# Echo of launched commands
set -x

# Code execution
for random_state in 0 1 2 3 4; do

    python -u ffnn_cross_val.py --desc_hidden hidden --data_path uspto_demo_data/uspto_CH.csv --model_dir "trained_model/FFNN_hidden_uspto_CH_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u ffnn_cross_val.py --desc_hidden desc --data_path uspto_demo_data/uspto_CH.csv --model_dir "trained_model/FFNN_desc_uspto_CH_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u cross_val.py --data_path uspto_demo_data/uspto_CH.csv --model_dir "trained_model/ml_QM_GNN_uspto_CH_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state



    python -u ffnn_cross_val.py --desc_hidden hidden --data_path uspto_demo_data/uspto_CX.csv --model_dir "trained_model/FFNN_hidden_uspto_CX_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u ffnn_cross_val.py --desc_hidden desc --data_path uspto_demo_data/uspto_CX.csv --model_dir "trained_model/FFNN_desc_uspto_CX_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u cross_val.py --data_path uspto_demo_data/uspto_CX.csv --model_dir "trained_model/ml_QM_GNN_uspto_CX_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state



    python -u ffnn_cross_val.py --desc_hidden hidden --data_path uspto_demo_data/uspto_others_delB.csv --model_dir "trained_model/FFNN_hidden_uspto_others_delB_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u ffnn_cross_val.py --desc_hidden desc --data_path uspto_demo_data/uspto_others_delB.csv --model_dir "trained_model/FFNN_desc_uspto_others_delB_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u cross_val.py --data_path uspto_demo_data/uspto_others_delB.csv --model_dir "trained_model/ml_QM_GNN_uspto_others_delB_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state



    python -u ffnn_cross_val.py --desc_hidden hidden --data_path uspto_demo_data/uspto_all.csv --model_dir "trained_model/FFNN_hidden_uspto_all_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

    python -u ffnn_cross_val.py --desc_hidden desc --data_path uspto_demo_data/uspto_all.csv --model_dir "trained_model/FFNN_desc_uspto_all_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state
    
    python -u cross_val.py --data_path uspto_demo_data/uspto_all.csv --model_dir "trained_model/ml_QM_GNN_uspto_all_${random_state}" --workers 50 --selec_epochs 50 --random_state $random_state

done
