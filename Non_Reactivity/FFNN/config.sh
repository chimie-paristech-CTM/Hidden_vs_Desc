#!/bin/bash

# test_path=../benchmarks/ClinTox/clintox_revised.csv
# dataset=ClinTox
# labels=("FDA_APPROVED" "CT_TOX")
# task=classification

# # test_path=../benchmarks/ESOL/esol_filtered.csv
# test_path=../benchmarks/ESOL/esol.csv
# dataset=ESOL
# labels=("measured_log_solubility")
# task=regression

# test_path=../benchmarks/hiv/all.csv
# dataset=HIV
# labels=("HIV_active")
# task=classification

test_path=../benchmarks/qm9/all.csv
dataset=QM9
labels=("mu" "alpha" "homo" "lumo" "gap" "r2" "zpve" "cv" "u0_atom" "u298_atom" "h298_atom" "g298_atom")
task=regression

# test_path=../benchmarks/FreeSolv/freesolv_.csv
# dataset=FreeSolv
# labels=("expt" "calc")
# task=regression


# FFNN based on 'hidden' or 'desc'
hidden_desc=hidden

# Keep as default
ab_mol=mol # molecule-level descriptors (the surrogate model trained with mol-level desc)

# FFNN Architecture
layers=3
hidden_size=1000
lr=0.0005
batch_size=50
epochs=100

# CHANGE ME! The Real Path to the chemprop_developing.
chemprop_dir=/home/echen/code/Hidden_vs_Desc/Non_Reactivity/chemprop_developing/ 