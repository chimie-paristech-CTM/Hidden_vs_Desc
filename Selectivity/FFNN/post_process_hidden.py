from rdkit import Chem
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

tqdm.pandas()

GLOBAL_SCALE = ['atom_hiddens']
ATOM_SCALE = None # No atom-wise normalisation now


def min_max_normalize_hidden(df, scalers=None, train_smiles=None):
    """
    Normalize the atom_hiddens features in the molecular data, applicable to multi-dimensional vector features.
    """

    if train_smiles is not None:
        ref_df = df[df.smiles.isin(train_smiles)]
    else:
        ref_df = df.copy()

    if scalers is None:
        scalers = get_scaler(ref_df)

    for column in GLOBAL_SCALE:
        scaler = scalers[column]

        # Processing multi-dimensional features: the scaler is applied to each column of every subvector.
        df[column] = df[column].apply(lambda x: scaler.transform(x))
        

    df = df[['smiles', 'atom_hiddens']]
    df = df.set_index('smiles')

    return df, scalers


def get_scaler(df):
    """
    To compute normalization parameters for multi-dimensional features like atom_hiddens, use MinMaxScaler to normalize each dimension independently.
    """
    scalers = {}
    for column in GLOBAL_SCALE:
        scaler = MinMaxScaler()

        data = np.concatenate(df[column].tolist(), axis=0)  # (total_atoms, d)
        scaler.fit(data) 
        scalers[column] = scaler

    return scalers


