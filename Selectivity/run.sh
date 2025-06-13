#!/bin/bash

# If your GPU cuda version doesn't support the code, please hide the GPU:
export CUDA_VISIBLE_DEVICES=""

# Code execution
random_state=0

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

