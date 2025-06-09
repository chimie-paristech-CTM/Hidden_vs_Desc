import os
import subprocess

def run_surrogate(test_file='tmp/species_reactivity_dataset.csv', chk_path = "surrogate_model/qmdesc_wrap/model.pt"):
    '''
    Changed by Emilien, now checkpoint_path can be modified and its default value is still the original model.
    '''

    path = "surrogate_model/predict.py"
    test_path = f"{test_file}"
    preds_path = "tmp/preds_surrogate.pkl"
    inputs = f"--test_path {test_path} --checkpoint_path {chk_path} --preds_path {preds_path}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)

    return None


def run_reactivity(trained_dir = 'reactivity_model/results/final_model_4/', target_column='DG_TS_tunn', ensemble_size=4, input_file='input_ffnn.csv', features=['dG_forward', 'dG_reverse', 'q_reac0', 'qH_reac0', 'q_reac1', 's_reac1', 'q_prod0',
                 's_prod0', 'q_prod1', 'qH_prod1', 'BV_reac1', 'BV_prod0', 'fr_dG_forward', 'fr_dG_reverse'], random_state=0):

    path = f"reactivity_model/predict.py"
    pred_file = f"tmp/{input_file}"
    save_dir = "tmp/"
    inputs = f"--pred_file {pred_file} --trained_dir {trained_dir} --save_dir {save_dir} --ensemble_size {ensemble_size} --target_column {target_column} --features {' '.join(features)} --random_state {random_state}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)

    return None


def run_cv(data_path = None, 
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
           features=['dG_forward', 'dG_reverse', 'q_reac0', 'qH_reac0', 'q_reac1', 's_reac1', 'q_prod0',
                 's_prod0', 'q_prod1', 'qH_prod1', 'BV_reac1', 'BV_prod0', 'fr_dG_forward', 'fr_dG_reverse']):
    
    path = f"reactivity_model/cross_val.py"
    inputs = f" --k_fold {k_fold} --hidden-size 230 --target_column {target_column} --batch-size {batch_size} \
    --learning_rate 0.0277 --lr_ratio 0.95 --random_state {random_state} --ensemble_size {ensemble_size}  --save_dir {save_dir} --features {' '.join(features)}"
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


def run_train(save_dir, 
              data_path = 'tmp/input_ffnn.pkl', 
              trained_dir = 'reactivity_model/results/final_model_4/', 
              transfer_learning = True, 
              target_column='DG_TS_tunn',
              ensemble_size=4,
              batch_size=64,
              features=['dG_forward', 'dG_reverse', 'q_reac0', 'qH_reac0', 'q_reac1', 's_reac1', 'q_prod0',
                 's_prod0', 'q_prod1', 'qH_prod1', 'BV_reac1', 'BV_prod0', 'fr_dG_forward', 'fr_dG_reverse'],
              hidden_size=None,
              random_state=0):
     
    path = f"reactivity_model/train.py"
    inputs = f" --data_path {data_path} --save_dir {save_dir} --ensemble_size {ensemble_size} --target_column {target_column} --batch-size {batch_size} --features {' '.join(features)} --random_state {random_state}"
    if transfer_learning:
         inputs += f" --trained_dir {trained_dir} --transfer_learning"
    if hidden_size:
        inputs += f" --hidden-size {hidden_size}"

    with open('out_file', 'a') as out:
        subprocess.run(f"python {path} {inputs}", shell=True, stdout=out, stderr=out)
    
    return None


    
