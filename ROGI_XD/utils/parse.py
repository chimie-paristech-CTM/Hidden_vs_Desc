import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Go Testing ROGI")
    # For WandB:
    parser.add_argument('--project', type=str, default="ROGI_XD_Synthetic", help="project name")
    parser.add_argument('--group', type=str, default="", help="group name")
    parser.add_argument('--notes', type=str, default="", help="notes")
    parser.add_argument('--tag', type=str, default="", help="tag name")

    #For Experiments:
    parser.add_argument('--seed', type=int, default=2025, help="random seed")
    parser.add_argument('--n_data_points', type=int, default=10000, help="number of data points")
    parser.add_argument('--n_noise_dim', type=int, default=128, help="number of feature dimensions noisy: X_2, ..., X_n")
    parser.add_argument('--noise_magnitude_X_1', type=float, default=0.001, help="Magnitude of noise adding to X_1")
    parser.add_argument('--noise_magnitude_X', type=float, default=0.512, help="Magnitude of noise adding to X_2, X_n")

    parser.add_argument('--if_log_image', type=int, default=1, help="whether to log images into WandB")
    parser.add_argument('--K_Fold', type=int, default=10, help="K folds for cross validation")
    parser.add_argument('--n_jobs', type=int, default=10, help="n processes during sklearn model training or cross validation. Warning: not compatible with multiprocessing of the main program!")
    parser.add_argument('--max_iter', type=int, default=500, help="max iterations while training models")


    return parser.parse_args()