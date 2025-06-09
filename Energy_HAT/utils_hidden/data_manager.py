import pandas as pd
import pickle
import os
import numpy as np
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

def load_or_create_pkl(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
    else:
        data = pd.DataFrame(columns=["dataset"])
    return data

def save_pkl(file_path, data):
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

def update_dataset(file_path, dataset_name, h, rmse, mae, r2):
    rmse=float(rmse)
    mae=float(mae)
    r2=float(r2)
    metrics = [rmse, mae, r2]
    
    df = load_or_create_pkl(file_path)
    
    if str(h) not in df.columns:
        df[str(h)] = None
    
    if dataset_name not in df["dataset"].values:
        new_row = {"dataset": dataset_name, str(h): metrics}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        dataset_index = df[df["dataset"] == dataset_name].index[0]
        df.at[dataset_index, str(h)] = metrics
    
    save_pkl(file_path, df)
    
def update_dataset_rogi(file_path, dataset_name, h, rogi_score):
    metrics = rogi_score
    
    df = load_or_create_pkl(file_path)
    
    if str(h) not in df.columns:
        df[str(h)] = None
    
    if dataset_name not in df["dataset"].values:
        new_row = {"dataset": dataset_name, str(h): metrics}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        dataset_index = df[df["dataset"] == dataset_name].index[0]
        df.at[dataset_index, str(h)] = metrics
    
    save_pkl(file_path, df)
    

def convert_csv(file_name):
    df = pd.read_pickle(file_name+'.pkl')
    df.to_csv(file_name+'.csv')
    


def split_metrics_tables(file_name):
    df = load_or_create_pkl(file_name+'.pkl')
    
    rmse_df = df.copy()
    mae_df = df.copy()
    r2_df = df.copy()
    
    for col in df.columns[1:]:  # 遍历所有 h 列
        rmse_df[col] = df[col].apply(lambda x: x[0] if isinstance(x, list) else None)
        mae_df[col] = df[col].apply(lambda x: x[1] if isinstance(x, list) else None)
        r2_df[col] = df[col].apply(lambda x: x[2] if isinstance(x, list) else None)
        
    save_pkl(file_name+'_rmse.pkl', rmse_df)
    save_pkl(file_name+'_mae.pkl', mae_df)
    save_pkl(file_name+'_r2.pkl', r2_df)
    
    return rmse_df, mae_df, r2_df

def calculate_r2_and_corr(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    corr, _ = pearsonr(y_true, y_pred)
    print(f"R2: {r2}")
    print(f"Pearson_Correlation: {corr}")
    return r2, corr

def mean_std(file_name='hidden_FFNN', n=5):
    '''
    read the pkl file [rmse, mae, r2] for [dataset] & [hidden_size] of different random_state, and calculate mean and standard deviation.
    
    file: [hidden_FFNNs_0.pkl] [hidden_FFNNs_atom_0.pkl] [desc_best_0.pkl] [desc_best_atom_0.pkl]
    
    n: number of random_states - should be continuous from 0: 0,1,2,3,4
    
    all dataFrame files should share the same raw/column (dataset, hidden_size) order!
    '''
    # 获取所有文件路径
    file_paths = [f"{file_name}_{i}.pkl" for i in range(n)]

    # 从 file_0 中获取基准结构（顺序）
    ref_df = pd.read_pickle(file_paths[0])
    datasets = ref_df["dataset"].tolist()
    hs = [col for col in ref_df.columns if col != "dataset"]

    # 收集所有指标
    metrics_dict = {}
    for file_path in file_paths:
        df = pd.read_pickle(file_path)
        for _, row in df.iterrows():
            dataset = row["dataset"]
            for h in hs:
                val = row[h]
                if val is None:
                    continue
                val = np.array(val)
                if np.isnan(val).any():
                    continue
                rmse, mae, r2 = row[h]
                key = (dataset, h)
                if key not in metrics_dict:
                    metrics_dict[key] = {"rmse": [], "mae": [], "r2": []}
                metrics_dict[key]["rmse"].append(rmse)
                metrics_dict[key]["mae"].append(mae)
                metrics_dict[key]["r2"].append(r2)

    # 构造结构化输出数据
    result_data = {}
    for dataset in datasets:
        result_data[dataset] = {}
        for h in hs:
            key = (dataset, h)
            if key in metrics_dict:
                m = metrics_dict[key]
                rmse_mean, rmse_std = np.mean(m["rmse"]), np.std(m["rmse"])
                mae_mean, mae_std = np.mean(m["mae"]), np.std(m["mae"])
                r2_mean, r2_std   = np.mean(m["r2"]),   np.std(m["r2"])
                result_data[dataset][h] = [rmse_mean, rmse_std, mae_mean, mae_std, r2_mean, r2_std]
            else:
                result_data[dataset][h] = None

    # 构造主 DataFrame（保持顺序）
    structured_df = pd.DataFrame(columns=["dataset"] + hs)
    for dataset in datasets:
        row = {"dataset": dataset}
        for h in hs:
            row[h] = result_data[dataset].get(h)
        structured_df = pd.concat([structured_df, pd.DataFrame([row])], ignore_index=True)

    # 保存主结构
    structured_df.to_csv(f"metric_all_{file_name}.csv", index=False)
    structured_df.to_pickle(f"metric_all_{file_name}.pkl")

    # 拆分生成6个指标文件
    metric_names = ["rmse_mean", "rmse_std", "mae_mean", "mae_std", "r2_mean", "r2_std"]
    metric_indices = {name: i for i, name in enumerate(metric_names)}
    metric_dataframes = {name: [] for name in metric_names}

    for dataset in datasets:
        row_data = {name: {"dataset": dataset} for name in metric_names}
        for h in hs:
            vals = result_data[dataset].get(h)
            for name, idx in metric_indices.items():
                row_data[name][h] = vals[idx] if vals is not None else None
        for name in metric_names:
            metric_dataframes[name].append(row_data[name])

    for name in metric_names:
        df = pd.DataFrame(metric_dataframes[name])
        df.to_csv(f"{name}_{file_name}.csv", index=False)


