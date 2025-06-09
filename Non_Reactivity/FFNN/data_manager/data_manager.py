import os
import pickle
import pandas as pd
import numpy as np
from scipy.stats import gmean
import argparse
#（1）对于每个label，首先在每个pkl文件中计算其在10个fold下的均值。然后计算上述均值在n+1个pkl文件中的均值和标准差。将结果保存至新的csv文件（每个label的效果的均值和标准差）。
# (2）在一个pkl文件中对于每个fold，计算不同label下的结果的几何平均作为当前fold的效果评价，将全部10个fold的上述效果评价求算术平均，作为当前pkl文件的效果评价。最后计算上述pkl效果评价在n+1个pkl文件间的均值和标准差。

def mean_std(file_prefix, n, output_csv="label_stats.csv"):
    """
    分析当前目录下 file_prefix + i.pkl (i ∈ [0, n]) 文件，执行以下两项任务：
    1. 计算每个 label 在 10 folds 下的平均值，并在所有文件上求均值和标准差，保存为 CSV。
    2. 每个文件：对每 fold 取所有 label 的几何平均，之后对10个 fold 做算术平均；
       最后在所有文件上统计这些整体评分的均值和标准差。

    参数：
        file_prefix (str): 文件名前缀，如 'xxx_'。
        n (int): 文件编号上限（包含 n）。
        output_csv (str): 保存每个 label 的均值和标准差的 CSV 文件名。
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

        # 任务 1：每个 label 的 10-fold 均值
        for label in df.index:
            mean_val = df.loc[label].mean()
            all_label_means.setdefault(label, []).append(mean_val)

        # 任务 2：每 fold 的几何平均 -> 算术平均
        fold_geom_means = gmean(df.values, axis=0)
        overall_score = fold_geom_means.mean()
        overall_scores.append(overall_score)

    if not all_label_means:
        print("No file is found at all")
        return

    # 输出每个 label 的均值和标准差为 CSV
    summary = [{
        'label': label,
        'mean': np.mean(vals),
        'std': np.std(vals)
    } for label, vals in all_label_means.items()]
    pd.DataFrame(summary).to_csv(output_csv, index=False)
    print(f"Label summary saved to {output_csv}")

    # 输出任务 2 的总评价结果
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
