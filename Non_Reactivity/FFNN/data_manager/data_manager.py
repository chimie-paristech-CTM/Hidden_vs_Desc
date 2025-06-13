import os
import pickle
import pandas as pd
import numpy as np
from scipy.stats import gmean
import argparse

def mean_std(file_prefix, n, output_csv="label_stats.csv"):
    """
    Compute label-wise and overall (geometric) mean and std.
    """
    all_label_means = {}
    overall_scores = []

    file_list = [f"{file_prefix}_{i}.pkl" for i in range(n)]

    for file_name in file_list:
        if not os.path.exists(file_name):
            print(f"{file_name} not exist!")
            continue

        with open(file_name, 'rb') as f:
            df = pd.read_pickle(f)

        # 1
        for label in df.index:
            mean_val = df.loc[label].mean()
            all_label_means.setdefault(label, []).append(mean_val)

        # 2
        fold_geom_means = gmean(df.values, axis=0)
        overall_score = fold_geom_means.mean()
        overall_scores.append(overall_score)

    if not all_label_means:
        print("No file is found at all")
        return

    # 1
    summary = [{
        'label': label,
        'mean': np.mean(vals),
        'std': np.std(vals)
    } for label, vals in all_label_means.items()]
    pd.DataFrame(summary).to_csv(output_csv, index=False)
    print(f"Label summary saved to {output_csv}")

    # 2
    overall_mean = np.mean(overall_scores)
    overall_std = np.std(overall_scores)
    print("Overall evaluation score across all files:")
    print(f"Mean: {overall_mean:.4f}, Std: {overall_std:.4f}")
    with open("overall_evaluation.txt", "w") as f:
        f.write("Overall evaluation score across all files:")
        f.write(f"Mean: {overall_mean:.4f}, Std: {overall_std:.4f}")
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", default='regression_FreeSolv_desc_mol', type=str)
    parser.add_argument("--n", default=5, type=int)
    args = parser.parse_args()
    
    mean_std(file_prefix=args.filename, n=args.n)
