# Synthetic Experiments for Roughness Index ROGI-XD

The following steps are included:
- Generate the synthetic data: $y \sim U(0,1)$, $x_0 = 0.5*(y-1) + N(0, \sigma)$, $x_1,...,x_n \sim N(0,\sigma')$.
- Calculate ROGI-XD scores.
- Cross Validation for several machine learning models.

To run this test:
- Create the conda environment `conda env create -f environment.yml` 
- Enter into the conda environment `conda activate rogi`
- Login with *WandB* for results analysis.
- Use `run.sh` to launch an experiment after changing the parameters within run.sh. 
- One can also use `python main.py --seed 2025 --n_data_points 10000 --n_noise_dim 128 --noise_magnitude_X_1 0.001 --noise_magnitude_X 0.512` to run it.