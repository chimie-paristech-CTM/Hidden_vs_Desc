import pandas as pd
from utils.log import create_logger
from utils.create_input_ffnn_hidden import create_input_ffnn_hidden
from utils.final_output import read_log
import subprocess
import yaml
from pathlib import Path
from utils.tantillo.final_functions import add_pred_tantillo_hidden
from utils.run_models import run_cv
from utils_hidden.data_manager import update_dataset

# data_manager_file_path = 'ours_4_FFNN.pkl'

def run_reactivity(trained_dir = 'tmp/cv_omega_data/fold_0', target_column='G_act', ensemble_size=4, input_file='input_ffnn_selectivity_hidden.pkl', save_dir='tmp/cv_omega_exp_data', features=['mol1_hidden', 'rad1_hidden', 'mol2_hidden', 'rad2_hidden', 'rad_atom1_hidden','rad_atom2_hidden']):

    path = f"reactivity_model/predict_hidden.py"
    pred_file = f"tmp/{input_file}"
    inputs = f"--pred_file {pred_file} --trained_dir {trained_dir} --save_dir {save_dir} --ensemble_size {ensemble_size} --target_column {target_column} --features {' '.join(features)}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)

    return None

def predict_hidden(test_file='tmp/species_reactivity_dataset.csv', chk_path="surrogate_model/qmdesc_wrap/model.pt"):
    #=====Make Prediction and Extract the Hidden Representations for Molecules and Radical Atoms=====
    path = "surrogate_model/predict_hidden.py"
    test_path = f"{test_file}"
    preds_path = "tmp/preds_surrogate_hidden.pkl"
    inputs = f"--test_path {test_path} --checkpoint_path {chk_path} --preds_path {preds_path}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)

#=====Define: Re-train M2 given Hidden Representations as Input=====
#NOTE the whole tmp/input_ffnn.pkl is for train and valid. Test set needs to be added additionally.
def run_train_M2(save_dir='reactivity_model/results/hidden', 
            data_path = None, 
            train_valid_set_path = None,
            test_set_path = None,
            trained_dir = 'reactivity_model/results/hidden/final_model_4/', 
            transfer_learning = False, 
            target_column='DG_TS_tunn',
            ensemble_size=4,
            batch_size=64,
            layers = 0,
            hidden_size=1024,
            dropout=0.0,
            lr=0.0277,
            random_state=0,
            lr_ratio=0.95,
            features=['mol1_hidden', 'rad1_hidden', 'mol2_hidden', 'rad2_hidden', 'rad_atom1_hidden','rad_atom2_hidden'],
            max_epochs=100,
            gpu=True):
    
    path = f"reactivity_model/train_hidden.py"
    inputs = f"--save_dir {save_dir} --ensemble_size {ensemble_size} --target_column {target_column} --batch-size {batch_size}"
    if transfer_learning:
        inputs += f" --trained_dir {trained_dir} --transfer_learning"
    if data_path:
        inputs += f" --data_path {data_path}"
    if train_valid_set_path:
        inputs += f" --train_valid_set_path {train_valid_set_path}"
    if test_set_path:
        inputs += f" --test_set_path {test_set_path}"
    # inputs += f" --data_path {data_path}  --train_valid_set_path {train_valid_set_path} --test_set_path {test_set_path}"
    if gpu:
        inputs += " --gpu"
    inputs += f" --layers {layers} --hidden-size {hidden_size} --dropout {dropout} --learning_rate {lr} --lr_ratio {lr_ratio} --max-epochs {max_epochs} --random_state {random_state} --features {' '.join(features)}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)
    
    return None


def run_cv_hidden(data_path = None, 
           target_column = 'DG_TS_tunn', 
           save_dir = 'tmp/', 
           k_fold = 10,
           ensemble_size = 4, 
           sample = None, 
           transfer_learning = False,
           trained_dir = 'reactivity_model/results/final_model_4/',
           random_state = 2,
           test_set = None,
           train_valid_set = None, 
           batch_size = 64,
           layers = 0,
           hidden_size = 230,
           dropout=0.0,
           lr = 0.0277,
           max_epochs=100,
           gpu=True,
           features=['mol1_hidden', 'rad1_hidden', 'mol2_hidden', 'rad2_hidden', 'rad_atom1_hidden','rad_atom2_hidden']):
    
    path = f"reactivity_model/cross_val_hidden.py"
    inputs = f" --k_fold {k_fold} --hidden-size {hidden_size} --target_column {target_column} --batch-size {batch_size} \
    --learning_rate {lr} --lr_ratio 0.95 --random_state {random_state} --ensemble_size {ensemble_size}  --save_dir {save_dir} --layers {layers} --max-epochs {max_epochs} --dropout {dropout} --features {' '.join(features)}" 
    if gpu:
        inputs += " --gpu"
    if data_path:
         inputs += f" --data_path {data_path}"
    if sample:
         inputs += f" --sample {sample}"
    if transfer_learning:
         inputs += f" --transfer_learning --trained_dir {trained_dir}"
    if test_set and train_valid_set:
         inputs += f" --test_set_path {test_set}  --train_valid_set_path {train_valid_set}"
         

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)
    
    return None


def hyper_opt_cv_hidden(transfer_learning=False, trained_dir='tmp/cv_in-house_data/fold_0', features=['mol1_hidden','rad2_hidden','rad_atom2_hidden'], target_column='DFT_Barrier', save_dir='tmp/cv_tantillo_data', k_fold=4, ensemble_size=4, random_state=0, data_path = None, test_set=None, train_valid_set=None, layers=1, hidden_size_M2=1024, dropout=0.0, lr=0.0277, gpu=True, logger=None, max_epochs=100, batch_size=64, hidden_size_M1=1200, dataset_name=None, if_log=True, flag_atom_only=None):
    '''
    flag_atom_only: only atom-level descriptors used to train the surrogate
    '''
    
    run_cv_hidden(transfer_learning=transfer_learning, trained_dir=trained_dir, features=features,  target_column=target_column, save_dir=save_dir, k_fold=k_fold, ensemble_size=ensemble_size, random_state=random_state, test_set=test_set, train_valid_set=train_valid_set, data_path=data_path, layers=layers, hidden_size=hidden_size_M2, dropout=dropout, lr=lr, gpu=gpu, max_epochs=max_epochs, batch_size=batch_size)

    logger.info('CV done')
    logger.info(f"Results in {save_dir}/ffn_train.log")
    mae, rmse, r2 = read_log(f"{save_dir}/ffn_train.log")
    mae = float(mae)
    rmse = float(rmse)
    r2 = float(r2)
    logger.info(f'{k_fold}-fold CV RMSE, MAE and R^2 for NN with a hidden representation: {rmse} {mae} {r2}')
    
    if if_log:
        if flag_atom_only:
            data_manager_file_path=f'hidden_FFNNs_atom_{random_state}.pkl'
        else:
            data_manager_file_path=f'hidden_FFNNs_{random_state}.pkl'
        update_dataset(file_path=data_manager_file_path, dataset_name=dataset_name, h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)

    cv = {"RMSE" : rmse, "MAE": mae, "R2": r2}
    args = {"hidden_size_M1":hidden_size_M1, "features":features, "layers":layers, "hidden_size_M2":hidden_size_M2, "dropout":dropout, "lr":lr, "transfer_learning":transfer_learning, "ensemble_size":ensemble_size, "max_epochs":max_epochs, "random_state":random_state}
    out_yaml = {"args": args, f"{k_fold}-fold cross-validation results": cv}
    out_str = yaml.dump(out_yaml, indent=2, default_flow_style=False)
    with open(Path(save_dir) / "cv_hyper_opt_simple.yaml", "a") as fp:
        fp.write(out_str)
        
    return rmse, mae, r2

def hyper_opt_up_hidden(save_dir='tmp/cv_tantillo_data', data_path = None, train_valid_set_path = 'tmp/tantillo_data/input_tantillo_hidden.pkl', test_set_path = 'tmp/tantillo_data/input_steroids_tantillo_hidden.pkl', trained_dir = 'tmp/cv_in-house_data/fold_0', transfer_learning = False, target_column='DFT_Barrier', ensemble_size=4, batch_size=64, layers = 0, hidden_size_M2=256, dropout=0.0, lr=0.0277, random_state=0, lr_ratio=0.95, features=['mol1_hidden','rad2_hidden', 'rad_atom2_hidden'], max_epochs=100, gpu=True, logger=None, hidden_size_M1=1200, dataset_name=None, if_log=True, flag_atom_only=None):
    
    run_train_M2(save_dir=save_dir, data_path = data_path, train_valid_set_path = train_valid_set_path, test_set_path = test_set_path, trained_dir = trained_dir, transfer_learning = transfer_learning, target_column=target_column, ensemble_size=ensemble_size, batch_size=batch_size, layers = layers, hidden_size=hidden_size_M2, dropout=dropout, lr=lr, random_state=random_state, lr_ratio=lr_ratio, features=features, max_epochs=max_epochs, gpu=gpu)

    logger.info('training done')
    logger.info(f"Results in {save_dir}/ffn_train.log")
    mae, rmse, r2 = read_log(f"{save_dir}/ffn_train.log")
    mae = float(mae)
    rmse = float(rmse)
    r2 = float(r2)
    logger.info(f'Upper bound of RMSE, MAE and R^2 for NN with a hidden representation: {rmse} {mae} {r2}')
    
    if if_log:
        if flag_atom_only:
            data_manager_file_path=f'hidden_FFNNs_atom_{random_state}.pkl'
        else:
            data_manager_file_path=f'hidden_FFNNs_{random_state}.pkl'
        update_dataset(file_path=data_manager_file_path, dataset_name=dataset_name, h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)

    metrics = {"RMSE" : rmse, "MAE": mae, "R2": r2}
    args = {"hidden_size_M1":hidden_size_M1, "features":features, "layers":layers, "hidden_size_M2":hidden_size_M2, "dropout":dropout, "lr":lr, "transfer_learning":transfer_learning, "ensemble_size":ensemble_size, "max_epochs":max_epochs, "random_state":random_state}
    out_yaml = {"args": args, f"upper bound of prediction": metrics}
    out_str = yaml.dump(out_yaml, indent=2, default_flow_style=False)
    with open(Path(save_dir) / "up_hyper_opt_simple.yaml", "a") as fp:
        fp.write(out_str)
        
    return rmse, mae, r2

