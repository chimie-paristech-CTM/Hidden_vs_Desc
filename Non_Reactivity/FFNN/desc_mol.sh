#!/bin/bash

source config.sh
#test_path
#chemprop_dir


results_dir_moment=../models/dipole_quadrupole_moments/random/ # directory containing model checkpoints [trained surrogate model]
preds_path_moment=../FFNN/tmp/dipole_quadrupole_moments.csv  # path to save Chemprop predicted ml-QM descriptors

echo 'Chemprop Predict: dipole_quadrupole_moments'
python $chemprop_dir/predict.py \
--test_path $test_path \
--preds_path $preds_path_moment \
--checkpoint_dir $results_dir_moment



results_dir_energy=../models/energy_gaps_IP_EA/random/ # directory containing model checkpoints [trained surrogate model]
preds_path_energy=../FFNN/tmp/energy_gaps_IP_EA.csv  # path to save Chemprop predicted ml-QM descriptors

echo 'Chemprop Predict: energy_gaps_IP_EA'
python $chemprop_dir/predict.py \
--test_path $test_path \
--preds_path $preds_path_energy \
--checkpoint_dir $results_dir_energy


out_merged_features=../FFNN/mol_desc.pkl

echo 'Deal with mol-level desc'
python mol_desc.py \
--desc_path_1 $preds_path_moment \
--desc_path_2 $preds_path_energy \
--out_merged_path $out_merged_features \

# --no_RBF
