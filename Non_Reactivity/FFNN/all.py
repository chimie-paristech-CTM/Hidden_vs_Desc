import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

import argparse
import os
import random
import copy

import logging

def create_logger_emilien(name='output.log') -> logging.Logger:
    """
    Creates a logger with a stream handler and a file handler.

    - The stream handler prints errors to the screen.
    - The file handler saves all log levels.

    :param name: Log file name.
    :return: The logger instance.
    """

    logger = logging.getLogger(name)  # Ensure each logger is unique
    logger.setLevel(logging.DEBUG)  # Allow all log levels

    if not logger.handlers:  # Prevent duplicate handlers
        # Create file handler that logs everything
        fh = logging.FileHandler(name, mode='a')  # Append mode
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

        # Create console handler for errors
        ch = logging.StreamHandler()
        ch.setLevel(logging.ERROR)
        ch.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))

        # Add handlers
        logger.addHandler(fh)
        logger.addHandler(ch)

        # **Key fix: Prevent log propagation to root logger**
        logger.propagate = False

    return logger

class data_manager:
    def __init__(self, path):
        self.path = path
        if not os.path.exists(path):
            df = pd.DataFrame()
            df.to_pickle(path)
            
    def update(self, value, label, fold):
        try:
            df = pd.read_pickle(self.path)
        except (FileNotFoundError, EOFError):
            df = pd.DataFrame()

        # 直接赋值：at[] 会自动创建行列
        df.at[label, fold] = value

        df.to_pickle(self.path)
        df.to_csv(self.path.replace('.pkl', '.csv'))

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# GPU/CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

'''
label_data:
smiles, label_1, label_2, ...

feature_data:
smiles, features

merged_data
smiles, features, label_1, label_2, ...
'''

def merge_label_and_features(label_csv_path, features_pkl_path, output_pkl_path):
    df_labels = pd.read_csv(label_csv_path).dropna(subset=['smiles'])
    df_features = pd.read_pickle(features_pkl_path).dropna(subset=['smiles', 'features'])
    df_merged = pd.merge(df_labels, df_features, on='smiles', how='inner')
    print(f"checking merged data: {len(df_labels)}={len(df_features)}={len(df_merged)}")
    df_merged.to_pickle(output_pkl_path)
    df_merged.to_csv(output_pkl_path.replace('.pkl', '.csv'))
    print(f"merged data saved in: {output_pkl_path}")

def load_data(merged_pkl_path, label_column):
    df = pd.read_pickle(merged_pkl_path)
    if label_column not in df.columns:
        raise ValueError(f"label '{label_column}' not exist!")
    X = np.stack(df['features'].apply(np.array)).astype(np.float32)
    y = df[label_column].astype(np.float32).values
    smiles = df['smiles'].tolist()
    return X, y, smiles

class FFNN(nn.Module):
    def __init__(self, input_size, args):
        super().__init__()
        task = args.task
        self.task = task
        layers = args.layers
        hidden_size = args.hidden_size
        
        model_layers = []
        model_layers.append(nn.Linear(input_size, hidden_size))
        model_layers.append(nn.ReLU())
        
        for _ in range(layers - 1):
            model_layers.append(nn.Linear(hidden_size, hidden_size))
            model_layers.append(nn.ReLU())

        model_layers.append(nn.Linear(hidden_size, 1))

        if task == 'classification':
            model_layers.append(nn.Sigmoid())
        else:
            model_layers.append(nn.Identity())

        self.model = nn.Sequential(*model_layers)
        # self.model = nn.Sequential(
        #     nn.Linear(input_size, 1000),
        #     nn.ReLU(),
        #     nn.Linear(1000, 1000),
        #     nn.ReLU(),
        #     nn.Linear(1000, 1000),
        #     nn.ReLU(),
        #     nn.Linear(1000, 1),
        #     nn.Sigmoid() if task == 'classification' else nn.Identity()
        # )

    def forward(self, x):
        return self.model(x)

def train_with_validation(model, train_loader, val_loader, args):
    task=args.task 
    epochs=args.epochs
    lr=args.lr
    
    model.to(device)
    criterion = nn.BCELoss() if task == 'classification' else nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_score = -np.inf if task == 'classification' else np.inf

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                all_preds.append(preds)
                all_labels.append(yb)
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        if task == 'classification':
            # preds_bin = (all_preds >= 0.5).float()
            # score = accuracy_score(all_labels.cpu(), preds_bin.cpu())
            score = roc_auc_score(all_labels.cpu().numpy(), all_preds.cpu().numpy())
            if score > best_score:
                best_score = score
                best_model_wts = copy.deepcopy(model.state_dict())
                print(f'New best model found in epoch {epoch}')
        else:
            score = mean_squared_error(all_labels.cpu(), all_preds.cpu(), squared=False)
            if score < best_score:
                best_score = score
                best_model_wts = copy.deepcopy(model.state_dict())
                print(f'New best model found in epoch {epoch}')

    model.load_state_dict(best_model_wts)
    return model

def evaluate(model, test_loader, task):
    model.eval()
    model.to(device)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            all_preds.append(preds)
            all_labels.append(yb)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    if task == 'classification':
        # preds_bin = (all_preds >= 0.5).float()
        # return accuracy_score(all_labels.cpu(), preds_bin.cpu())
        # ROC-AUC expects raw scores (sigmoid output), not hard labels
        return roc_auc_score(all_labels.cpu().numpy(), all_preds.cpu().numpy())
    else:
        return mean_squared_error(all_labels.cpu(), all_preds.cpu(), squared=False)

def cross_validate(X, y, args):
    dm_path = f"{args.task}_{args.dataset}_{args.hidden_desc}_{args.ab_mol}_{args.random_state}.pkl"
    dm = data_manager(dm_path)
    
    task = args.task 
    epochs=args.epochs
    folds=args.folds 
    batch_size=args.batch_size 
    hidden_desc=args.hidden_desc 
    dataset=args.dataset 
    label=args.label
    ab_mol = args.ab_mol
    random_state=args.random_state
    
    #Logging: Note the experimental settings
    logger = create_logger_emilien('FFNN_Hidden_vs_Desc.log')
    logger.info(f'\n\n>>>{ab_mol.upper()}-{dataset.upper()}-{label.upper()}-{hidden_desc.upper()}-Random_State_{random_state}:')
    logger.info(f'>>>{folds}-fold cross validation for {task} task on {dataset} dataset\'s {label} label, with FFNN({args.layers}-layer, {args.hidden_size}-width, {args.lr}-lr, {epochs}-epochs, {batch_size}-batch) based on {hidden_desc.upper()} of {ab_mol}-level surrogate model.')
    if hidden_desc == 'hidden':
        if ab_mol == 'ab':
            logger.info(f'Experimental Settings: mol_hidden = [ mean(atom_hidden) | mean(bond_hidden) ] = 500+500 dim, where the hiddens come from **one** of the atom-bond-level surrogate models (the mean of the hidden space is considered meaningless).')
        elif ab_mol == 'mol':
            logger.info(f'Experimental Settings: mol_hidden = [ mol_hidden_1 | mol_hidden_2 ] = 700+900 dim, coming from 2 mol-level surrogate models trained for moment and energy.')
            
    elif hidden_desc == 'desc':
        if ab_mol == 'ab':
            logger.info(f'Experimental Settings: mol_desc = [ mean(atom_desc) | mean(bond_desc) ] = 650+200 dim, where descriptors are predicted by an ensemble of **5** atom-bond-level surrogate models and expanded through RBF. This follows the workflow of the augmented Chemprop.')
        elif ab_mol == 'mol':
            logger.info(f'Experimental Settings: mol_desc = [ 20 desc ] or [ 20 RBF(desc) ] = 20 or 20*50 dim, depending on --no_RBF of desc_mol.sh')
    else:
        pass
        
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = []

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(X)):
        print(f"Fold {fold + 1}/{folds}")
        X_train_val, X_test = X[train_val_idx], X[test_idx]
        y_train_val, y_test = y[train_val_idx], y[test_idx]

        val_size = int(len(X_train_val) / (folds-1))  # e.g., 1/9 of train_val
        val_idx = np.random.RandomState(seed=random_state).choice(np.arange(len(X_train_val)), size=val_size, replace=False)
        train_idx = np.setdiff1d(np.arange(len(X_train_val)), val_idx)

        X_train, X_val = X_train_val[train_idx], X_train_val[val_idx]
        y_train, y_val = y_train_val[train_idx], y_train_val[val_idx]

        train_loader = DataLoader(TensorDataset(
            torch.tensor(X_train), torch.tensor(y_train).unsqueeze(1)), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(
            torch.tensor(X_val), torch.tensor(y_val).unsqueeze(1)), batch_size=batch_size)
        test_loader = DataLoader(TensorDataset(
            torch.tensor(X_test), torch.tensor(y_test).unsqueeze(1)), batch_size=batch_size)

        model = FFNN(X.shape[1], args=args)
        model = train_with_validation(model, train_loader, val_loader, args)
        score = evaluate(model, test_loader, task)
        scores.append(score)

        metric = 'ROC-AUC' if task == 'classification' else 'RMSE'
        print(f"Fold {fold + 1} {metric}: {score:.4f}")
        logger.info(f"Fold {fold + 1} {metric}: {score:.4f}")
        dm.update(score, args.label, fold+1)

    mean_score = np.mean(scores)
    std_score = np.std(scores)
    metric = 'ROC-AUC' if task == 'classification' else 'RMSE'
    print(f"Final {metric}: {mean_score:.4f} ± {std_score:.4f}")
    logger.info(f">>>Final {metric}: {mean_score:.4f} ± {std_score:.4f}")
    logger.info(">>>")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden_desc', choices=['hidden', 'desc'], required=True)
    parser.add_argument('--ab_mol', choices=['mol', 'ab'], required=True)
    parser.add_argument('--label_csv', type=str, required=True)
    parser.add_argument('--feature_pkl', type=str, required=True)
    parser.add_argument('--merged_pkl', type=str, default='merged.pkl')
    parser.add_argument('--label', type=str, required=True)
    parser.add_argument('--task', choices=['classification', 'regression'], required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=50)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--hidden_size', type=int, default=1000)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--random_state', type=int, default=0)
    parser.add_argument('--dataset', type=str, required=True)
    args = parser.parse_args()

    set_seed(args.random_state)

    merge_label_and_features(args.label_csv, args.feature_pkl, args.merged_pkl)

    X, y, smiles = load_data(args.merged_pkl, args.label)

    cross_validate(X, y, args)

if __name__ == '__main__':
    main()