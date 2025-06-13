#!/bin/bash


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

for random_state in 0; do
    for label in "${labels[@]}"
    do
        echo $random_state
        echo $label
        bash run_ffnn.sh "$label" "$random_state"
    done
done

# bash clear.sh