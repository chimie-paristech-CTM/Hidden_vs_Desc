import os
import pickle

import pandas as pd
from rdkit import Chem
from qmdesc_hidden.handler import ReactivityDescriptorHandler_hidden
from tqdm import tqdm

def reaction_to_reactants(reactions):
    reactants = set()
    for r in reactions:
        rs = r.split('>')[0].split('.')
        reactants.update(set(rs))
    return list(reactants)


def predict_desc_hidden(args, normalize=True):

    def num_atoms_bonds(smiles):
        m = Chem.MolFromSmiles(smiles)

        m = Chem.AddHs(m)

        return len(m.GetAtoms()), len(m.GetBonds())


    # predict descriptors for reactants in the reactions
    reactivity_data = pd.read_csv(args.data_path, index_col=0)
    reactants = reaction_to_reactants(reactivity_data['rxn_smiles'].tolist())

    print('Predicting Hidden Rrepresentations for reactants...')

    handler_hidden = ReactivityDescriptorHandler_hidden(args=args)
    hiddens = []
    for smiles in tqdm(reactants):
        hiddens.append(handler_hidden.predict(smiles))

    df = pd.DataFrame(hiddens) # Each row is a reacting molecule

    # invalid = check_chemprop_out(df)
    # # FIXME remove invalid molecules from reaction dataset
    # TODO 如果预测的desc是NaN的，那么对应的M1 Hidden可能也没有价值。另外为了保证比较的公平，Hidden数据集中也应该去掉相应的分子（首先确认USPTO中存在这样的例子）。
    # print(invalid)

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    df.to_pickle(os.path.join(args.output_dir, 'reactants_hiddens.pickle'))
    df.to_csv(os.path.join(args.output_dir, 'reactants_hiddens.csv'))

    return df
