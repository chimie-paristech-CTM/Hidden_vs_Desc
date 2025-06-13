# Non-Reactivity Prediction for Molecules

## Folder/Files

- `FFNN`: Here contains all the code and scripts for running 10-fold CV of FFNN based on hidden representations or (RBF-expanded) predicted descriptors.

- `chemprop_developing`: a Chemprop version that is first adapted by [Li et al.](https://github.com/oscarwumit/chemprop_developing) (see also [1]) and then by us.

## Run
- First get into the dir `/FFNN` and create an empty folder `/FFNN/tmp/`. 
- Then configure in the `config.sh`. First change the dir to chemprop_developing. And then you can switch among different benchmarks by comment/uncomment.  
- Be careful of `--no_RBF` option in the last line of `desc_mol.sh`.
- Use `main.sh` to run the experiments.

## Note
Benchmarking datasets are available on [MoleculeNet](https://moleculenet.org/datasets-1).

## References

[1] When Do Quantum Mechanical Descriptors Help Graph Neural Networks to Predict Chemical Properties? Shih-Cheng Li, Haoyang Wu, Angiras Menon, Kevin A. Spiekermann, Yi-Pei Li, and William H. Green. Journal of the American Chemical Society 2024 146 (33), 23103-23120. DOI: 10.1021/jacs.4c04670
