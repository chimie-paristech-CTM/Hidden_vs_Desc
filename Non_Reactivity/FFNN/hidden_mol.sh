#!/bin/bash

source config.sh
#test_path
#dataset
#chemprop_dir


echo "Chemprop Predict: dipole_quadrupole_moments"
results_dir=../models/dipole_quadrupole_moments/random/ # directory containing model checkpoints [trained surrogate model]
python $chemprop_dir/predict.py \
--test_path $test_path \
--checkpoint_dir $results_dir \
--preds_path ../FFNN/tmp/tmp_1.csv \
--extract_hidden
# extract_hidden = True : extract the hidden space of the Chemprop(M1) and then organize it.

echo 'rename the first mol_hidden.pkl by dipole_quadrupole_moments'
mv mol_hidden.pkl mol_hidden_1.pkl
mv mol_hidden.csv mol_hidden_1.csv



echo "Chemprop Predict: energy_gaps_IP_EA"
results_dir=../models/energy_gaps_IP_EA/random/ # directory containing model checkpoints [trained surrogate model]
python $chemprop_dir/predict.py \
--test_path $test_path \
--checkpoint_dir $results_dir \
--preds_path ../FFNN/tmp/tmp_2.csv \
--extract_hidden
# extract_hidden = True : extract the hidden space of the Chemprop(M1) and then organize it.

echo 'rename the second mol_hidden.pkl by energy_gaps_IP_EA'
mv mol_hidden.pkl mol_hidden_2.pkl
mv mol_hidden.csv mol_hidden_2.csv


echo 'merge 2 mol_hidden.pkl'
python mol_hidden.py