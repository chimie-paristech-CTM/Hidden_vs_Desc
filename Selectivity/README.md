# Regioselectivity Prediction for General Substitution Reactions

## Files
This repo is adapted from the [source code of Guan et al.](https://github.com/yanfeiguan/reactivity_predictions_substitution) (see also their [paper](https://doi.org/10.1039/D0SC04823B)), where you can find more supporting information regarding the code environment.

## Environment
- The environment used by this "old-fashioned" code may not be supported by nowadays GPU drivers; therefore, it is recommended to hide the GPU when running the script. For the current code, test is only done for CPU mode.

- Installing the `qmdesc` package (through `pip`) is a must, while the folder `qmdesc_hidden` is revised by us for the use of hidden representation-based approach.

- an empty folder `trained_model` is created to initialize the training.

## Run
- Use `run.sh` to run 10-fold cross validation with hidden-FFNN, desc-FFNN, and ml-QM-GNN.

- Reactions containing element B are sometimes removed because: *very few reactions containing B and if the model doesn't know about B during the training, it will raise an error during the test*. This will not make a difference on the performance comparison.
