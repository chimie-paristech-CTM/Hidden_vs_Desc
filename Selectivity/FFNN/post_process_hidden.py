from rdkit import Chem
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

tqdm.pandas()

GLOBAL_SCALE = ['atom_hiddens']
ATOM_SCALE = None  # 暂不涉及按原子类型归一化


def min_max_normalize_hidden(df, scalers=None, train_smiles=None):
    """
    对分子数据中的 `atom_hiddens` 特征进行归一化，适用于多维向量特征。
    """

    if train_smiles is not None:
        ref_df = df[df.smiles.isin(train_smiles)]
    else:
        ref_df = df.copy()

    if scalers is None:
        scalers = get_scaler(ref_df)

    for column in GLOBAL_SCALE:
        scaler = scalers[column]

        # 处理多维特征：scaler 作用于每个子向量的每一列
        df[column] = df[column].apply(lambda x: scaler.transform(x))
        

    df = df[['smiles', 'atom_hiddens']]
    df = df.set_index('smiles')

    return df, scalers


def get_scaler(df):
    """
    计算 `atom_hiddens` 这种多维特征的归一化参数，使用 MinMaxScaler 对每个维度分别归一化。
    """
    scalers = {}
    for column in GLOBAL_SCALE:
        scaler = MinMaxScaler()

        # 获取所有数据并展平，确保每个维度独立归一化
        data = np.concatenate(df[column].tolist(), axis=0)  # 变成 (total_atoms, d)
        scaler.fit(data)  # 计算所有维度的 min-max 归一化参数
        scalers[column] = scaler  # 归一化器存储

    return scalers


