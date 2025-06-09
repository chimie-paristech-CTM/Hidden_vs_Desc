#!/bin/bash

python -u train.py --data_path 'trainset_surrogate_model.pkl' --separate_test_path 'testset_surrogate_model.pkl' --bond_targets none --save_dir 'M1_trained_with_atom_desc_only' --early_stopping --mol_ext_targets none --atom_targets 'spin_densities' 'charges_all_atom' --mol_int_targets none --atom_constraints 1 1 --explicit_Hs --depth 5 --patience 5  --epoch 100 --hidden_size 1200 --ffn_hidden_size 900 --ffn_num_layers 4 --target_scaling --no_atom_scaling --target_scaler_type 'StandardScaler'

