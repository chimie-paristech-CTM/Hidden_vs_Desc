from argparse import ArgumentParser
import os
from tqdm import tqdm
import pandas as pd
import numpy as np
from joblib import Parallel, delayed

mol_target_names = [
    'mulliken_dipole_tot', 
    'mulliken_quadrupoles', 
    'HOMO-3/LUMO', 
    'HOMO-3/LUMO+1',
    'HOMO-3/LUMO+2',
    'HOMO-3/LUMO+3',
    'HOMO-2/LUMO',
    'HOMO-2/LUMO+1',
    'HOMO-2/LUMO+2',
    'HOMO-2/LUMO+3',
    'HOMO-1/LUMO',
    'HOMO-1/LUMO+1',
    'HOMO-1/LUMO+2',
    'HOMO-1/LUMO+3',
    'HOMO/LUMO',
    'HOMO/LUMO+1',
    'HOMO/LUMO+2',
    'HOMO/LUMO+3',
    'IP',
    'EA',
    ]


def rbf_expansion(expanded, mu=0, delta=0.01, kmax=8):
    k = np.arange(0, kmax)
    return np.exp(-((expanded - (mu + delta * k)) ** 2) / delta)

# def do_rbf(row, desc, mu, delta, kmax=50):
#     _mol_desc_ = np.array(row[desc]).reshape(-1, 1)
#     _mol_desc_ = np.apply_along_axis(rbf_expansion, -1, _mol_desc_, mu, delta, kmax)

def do_rbf(row, desc, mu, delta, kmax=50):
    _mol_desc_ = row[desc] # a scalar
    _mol_desc_ = rbf_expansion(_mol_desc_, mu=mu, delta=delta, kmax=kmax)
    return _mol_desc_ # shape(n,)


def get_mol_RBF(row):
    '''
    row --> [mol_1_rbf | mol_n_rbf], share one column 'features'
    '''
    
    #TODO Check the desc's range and change mu and delta:
    # mu = min_value
    # delta = (max_value - min_value) / (50-1)
    
    _mulliken_dipole_tot = do_rbf(row=row, desc='mulliken_dipole_tot', mu=0.0, delta=0.4, kmax=50) # 0 ～ 20
    _mulliken_quadrupoles = do_rbf(row=row, desc='mulliken_quadrupoles', mu=-100.0, delta=4.0, kmax=50) # -100 ~ 100
    
    # -0.2 ~ 1.1
    _HOMO_3_LUMO = do_rbf(row=row, desc='HOMO-3/LUMO', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_3_LUMO_1 = do_rbf(row=row, desc='HOMO-3/LUMO+1', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_3_LUMO_2 = do_rbf(row=row, desc='HOMO-3/LUMO+2', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_3_LUMO_3 = do_rbf(row=row, desc='HOMO-3/LUMO+3', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_2_LUMO = do_rbf(row=row, desc='HOMO-2/LUMO', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_2_LUMO_1 = do_rbf(row=row, desc='HOMO-2/LUMO+1', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_2_LUMO_2 = do_rbf(row=row, desc='HOMO-2/LUMO+2', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_2_LUMO_3 = do_rbf(row=row, desc='HOMO-2/LUMO+3', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_1_LUMO = do_rbf(row=row, desc='HOMO-1/LUMO', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_1_LUMO_1 = do_rbf(row=row, desc='HOMO-1/LUMO+1', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_1_LUMO_2 = do_rbf(row=row, desc='HOMO-1/LUMO+2', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_1_LUMO_3 = do_rbf(row=row, desc='HOMO-1/LUMO+3', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_LUMO = do_rbf(row=row, desc='HOMO/LUMO', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_LUMO_1 = do_rbf(row=row, desc='HOMO/LUMO+1', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_LUMO_2 = do_rbf(row=row, desc='HOMO/LUMO+2', mu=-0.2, delta=0.026, kmax=50)
    _HOMO_LUMO_3 = do_rbf(row=row, desc='HOMO/LUMO+3', mu=-0.2, delta=0.026, kmax=50)
    
    _IP = do_rbf(row=row, desc='IP', mu=0.0, delta=0.016, kmax=50) # [Hartree] 0.0 ~ 0.8
    _EA = do_rbf(row=row, desc='EA', mu=-0.25, delta=0.01, kmax=50) # [Hartree] -0.25 ~ 0.25

    
    mol_qm_descriptor = np.concatenate(
        [_mulliken_dipole_tot,
        _mulliken_quadrupoles,
        _HOMO_3_LUMO, 
        _HOMO_3_LUMO_1, 
        _HOMO_3_LUMO_2,
        _HOMO_3_LUMO_3,
        _HOMO_2_LUMO,
        _HOMO_2_LUMO_1,
        _HOMO_2_LUMO_2,
        _HOMO_2_LUMO_3,
        _HOMO_1_LUMO, 
        _HOMO_1_LUMO_1,
        _HOMO_1_LUMO_2,
        _HOMO_1_LUMO_3,
        _HOMO_LUMO,
        _HOMO_LUMO_1,
        _HOMO_LUMO_2,
        _HOMO_LUMO_3,
        _IP,
        _EA],
        axis=-1,
    ) #shape(n,)
    
    d = pd.DataFrame({'features': [mol_qm_descriptor]})

    return d



def csv2pkl(args):
    df_1 = pd.read_csv(args.desc_path_1, delimiter=",")
    df_2 = pd.read_csv(args.desc_path_2, delimiter=",")
    df = pd.merge(df_1, df_2, on='smiles', how='inner')
    print(f'checking before merging 2 mol-level desc: {len(df_1)}={len(df_2)}={len(df)}')
    df_mol = df.loc[:, ['smiles']+mol_target_names].copy()
    del df

    # for i in tqdm(range(len(df_mol))):
    #     for column in mol_target_names:
    #         value = df_mol[column][i]
    #         value = value.replace("None", "null")
    #         value = np.fromstring(value[1:-1], dtype=float, sep=" ")
    #         df_mol[column][i] = value

    if not args.no_RBF:
        # mol
        mol_rows = [row for _, row in df_mol.iterrows()]
        df_mol_list = Parallel(n_jobs=-1, backend="multiprocessing", verbose=5)(delayed(get_mol_RBF)(row) for row in mol_rows)

        RBF_mol_features_df = pd.concat(df_mol_list, ignore_index=True)
        del df_mol_list
        
        RBF_mol_features_df.insert(0, 'smiles', df_mol['smiles'].values)

        RBF_mol_features_df.to_pickle(args.out_merged_path)
        RBF_mol_features_df.to_csv(args.out_merged_path.replace('.pkl','.csv'))
        del RBF_mol_features_df

    else:
        df_mol['features'] = df_mol[mol_target_names].apply(lambda row: np.array(row.values, dtype=float), axis=1)
        df_mol = df_mol.drop(columns=mol_target_names)
        
        df_mol.to_pickle(args.out_merged_path)
        df_mol.to_csv(args.out_merged_path.replace('.pkl','.csv'))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--desc_path_1", type=str)
    parser.add_argument("--desc_path_2", type=str)
    parser.add_argument(
        "--no_RBF",
        help="Whether to use RBF expension",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--out_merged_path",
        help="directory to save merged features: mol_desc.pkl",
        type=str,
    )
    args = parser.parse_args()
    csv2pkl(args)
