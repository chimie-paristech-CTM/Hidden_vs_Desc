import pandas as pd
import numpy as np

def merge_mol_hidden(path_1='mol_hidden_1.pkl', path_2='mol_hidden_2.pkl', out_merged_path='mol_hidden.pkl'):
    df_1 = pd.read_pickle(path_1)
    df_2 = pd.read_pickle(path_2)
    
    df_merged = pd.merge(df_1, df_2, on='smiles', how='inner', suffixes=('_1', '_2'))

    df_merged['features'] = df_merged.apply(
        lambda row: np.concatenate([row['features_1'], row['features_2']]),
        axis=1
    )

    df_final = df_merged[['smiles', 'features']]
    
    df_final.to_pickle(out_merged_path)
    df_final.to_csv(out_merged_path.replace('.pkl', '.csv'))
    

if __name__ == "__main__":
    merge_mol_hidden()