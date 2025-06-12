#!/bin/bash
project=ROGI_XD_Synthetic
seed=2025
n_data_points=10000
n_noise_dim=128
noise_magnitude_X_1=0.001
noise_magnitude_X=0.512

echo "Generate Synthetic Data, Compute ROGI-XD, and Train Machine Learning Models"
python main.py \
--project $project \
--seed $seed \
--n_data_points $n_data_points \
--n_noise_dim $n_noise_dim \
--noise_magnitude_X_1 $noise_magnitude_X_1 \
--noise_magnitude_X $noise_magnitude_X