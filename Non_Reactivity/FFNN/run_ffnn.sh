#!/bin/bash

source config.sh
#hidden_desc
#ab_mol
#test_path
#task
#dataset
#epochs
#batch_size
merged_pkl=../FFNN/tmp/merged_data.pkl
label="$1" #from main.sh
random_state="$2" #from main.sh


if [ "$hidden_desc" = "hidden" ]; then
    feature_path=../FFNN/mol_hidden.pkl
elif [ "$hidden_desc" = "desc" ]; then
    feature_path=../FFNN/mol_desc.pkl
else
    echo "hidden_desc error"
    exit 1
fi

python -u all.py \
--hidden_desc $hidden_desc \
--ab_mol $ab_mol \
--label_csv $test_path \
--feature_pkl $feature_path \
--merged_pkl $merged_pkl \
--label $label \
--task $task \
--epochs $epochs \
--batch_size $batch_size \
--dataset $dataset \
--layers $layers \
--hidden_size $hidden_size \
--lr $lr \
--random_state $random_state