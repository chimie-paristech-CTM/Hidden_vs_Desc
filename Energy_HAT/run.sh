#!/bin/bash

# Code execution
# DO NOT RUN MULTIPLE SCRIPTS AT THE SAME TIME!
random_state=0
hidden_size=1200
# run with the best hyperparams found when h=1200.
python -u hidden.py --dataset in_house --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset omega --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset omega_exp --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset hong --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset omega_bietti_hong --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset tantillo --chk_path_hidden $hidden_size --random_state $random_state

python -u hidden.py --dataset rmechdb --chk_path_hidden $hidden_size --random_state $random_state

python -u desc.py --hidden_size_M1 $hidden_size --random_state $random_state
