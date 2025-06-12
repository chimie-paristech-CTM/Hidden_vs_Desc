#!/bin/bash

# Code execution
# DO NOT RUN MULTIPLE SCRIPTS AT THE SAME TIME!
random_state=0
python -u hidden_atom.py --dataset in_house --random_state $random_state 
python -u hidden_atom.py --dataset omega --random_state $random_state 
python -u hidden_atom.py --dataset omega_exp --random_state $random_state 
python -u hidden_atom.py --dataset hong --random_state $random_state 
python -u hidden_atom.py --dataset omega_bietti_hong --random_state $random_state 
python -u hidden_atom.py --dataset tantillo --random_state $random_state 
python -u hidden_atom.py --dataset rmechdb --random_state $random_state 
python -u desc_atom.py  --random_state $random_state
