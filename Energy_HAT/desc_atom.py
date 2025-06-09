import pandas as pd
from utils.log import create_logger_emilien
from utils.input_for_pred import create_input_pred
from utils.run_models import run_surrogate, run_cv, run_train, run_reactivity
from utils.create_input_ffnn import create_input_ffnn_atom_desc
from utils.final_output import read_log, get_stats
from utils.baseline.final_functions import get_cross_val_accuracy_ada_boost_regression, get_cross_val_accuracy_rf_descriptors
from utils.baseline.final_functions import get_accuracy_linear_regression, get_accuracy_rf_descriptors
from utils.tantillo.final_functions import add_pred_tantillo_atom_desc
from utils.omega.final_functions import exp_data_corr
from utils.common import prepare_df
from utils_hidden.utils_hidden import reproduce_RMechDB
import argparse
import numpy as np
import random
import sklearn

from utils_hidden.data_manager import update_dataset
from utils_hidden.file_remover import remove_file, remove_folder

def reproduce(hidden_size_M1=1200, random_state=0):
    '''hidden size is fixed to 1200'''
    
    #Pre-trained Model's dir
    pretrain_in_house_4 = 'tmp/cv_own_dataset_4/fold_0' # to replace 'reactivity_model/results/final_model_4', which is also default.
    pretrain_omega_4 = '' # train M2 on Omega and directly test on Selectivity, (while training on Omega, M2 is pre-trained on House)
    pretrain_hong_4 = '' # use an M2 newly trained on Hong to fine-tune on Bietti (the trained_dir won't exist until the CV on Hong is done). 
    
    remove_folder(pretrain_in_house_4)
    
    # Check the randomness
    np.random.seed(random_state)
    random.seed(random_state)
    sklearn.utils.check_random_state(random_state)
    
    data_manager_file_path = f'desc_best_atom_{random_state}.pkl'
    
    checkpoint_path = f"surrogate_model/M1_trained_with_atom_desc_only/model_0/model.pt"
    
    # cross-validation in-house HAT dataset
    logger = create_logger_emilien(f'desc_atom.log')
    
    logger_simple = create_logger_emilien(f'desc_simple_atom.log')
    logger_simple.info('='*30)
    logger_simple.info('Only the results that are expected to be of interset are recorded here.')
    logger_simple.info(f'The M1 is trained with atom-level descriptors only.')
    
    logger.info('********************************')
    logger.info(f'======= In-HOUSE DATASET  M1 hidden_size={hidden_size_M1}=======')
    df = pd.read_csv('tmp/own_dataset/reactivity_database_corrected.csv', index_col=0)
    create_input_pred(df=df, target_column='dG_act_corrected', target_column_2='dG_rxn')
    run_surrogate(chk_path=checkpoint_path)
    logger.info('Surrogate model done')
    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/reactivity_database_mapped.csv', 'dG_act_corrected')

    run_cv('tmp/input_ffnn.pkl', 'dG_act_corrected', 'tmp/cv_own_dataset_4', 10, 4, random_state=random_state, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'])
    logger.info('CV done')
    logger.info('Results in tmp/cv_own_dataset_4/ffn_train.log')
    mae, rmse, r2 = read_log('tmp/cv_own_dataset_4/ffn_train.log')
    logger.info(f'10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation and 4 ensembles: {rmse} {mae} {r2}')
    logger_simple.info('**********IN-HOUSE**********')
    logger_simple.info(f'10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation and **4** ensembles: {rmse} {mae} {r2}')
    update_dataset(file_path=data_manager_file_path, dataset_name='in-house', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)

    # tantillo dataset (DOI: https://doi.org/10.1002/cmtd.202100108)
    logger.info('********************************')
    logger.info(f'======= TANTILLO DATASET  M1 hidden_size={hidden_size_M1}=======')
    features = ['s_rad'] # After removing 'Buried_vol', only one desc is leveraged.
    run_surrogate(test_file='tmp/tantillo_data/species_reactivity_tantillo_dataset.csv', chk_path=checkpoint_path)
    logger.info('Surrogate model done')
    add_pred_tantillo_atom_desc(train_file='tmp/tantillo_data/clean_data_tantillo.csv',
                      test_file='tmp/tantillo_data/clean_data_steroids_tantillo.csv', 
                      pred_file='tmp/preds_surrogate.pkl')
    df_train_tantillo = pd.read_pickle('tmp/tantillo_data/input_tantillo.pkl')
    df_test_tantillo = pd.read_pickle('tmp/tantillo_data/input_steroids_tantillo.pkl')
    df_train_tantillo = prepare_df(df_train_tantillo, features)
    df_test_tantillo = prepare_df(df_test_tantillo, features)
    rmse_tantillo_lr, mae_tantillo_lr, r2_tantillo_lr = get_accuracy_linear_regression(df_train_tantillo, df_test_tantillo, logger, 'DFT_Barrier')
    logger_simple.info('**********TANTILLO**********')
    logger_simple.info(f'RMSE, MAE and R^2 for linear regression: {rmse_tantillo_lr} {mae_tantillo_lr} {r2_tantillo_lr}')
    
    #========== FFNN on tantillo ==========
    
    df_train_tantillo.to_pickle('tmp/tantillo_data/input_tantillo_train_valid.pkl')
    df_test_tantillo.to_pickle('tmp/tantillo_data/input_steroids_tantillo_test.pkl')
    
    remove_folder('tmp/reprd_tantillo_data_emilien')
    
    run_train(save_dir='tmp/reprd_tantillo_data_emilien', data_path='tmp/tantillo_data/input_tantillo_train_valid.pkl', trained_dir=pretrain_in_house_4, transfer_learning=False, target_column='DFT_Barrier', ensemble_size=4, batch_size=64, features=features, hidden_size=200, random_state=random_state)
    
    run_reactivity(trained_dir='tmp/reprd_tantillo_data_emilien', target_column='DFT_Barrier', ensemble_size=4, input_file='tantillo_data/input_steroids_tantillo_test.pkl', features=features, random_state=random_state)
    
    df_tantillo_pred = pd.read_csv('tmp/pred.csv')
    mae_tantillo_ffnn, rmse_tantillo_ffnn, r2_tantillo_ffnn = get_stats(df_test_tantillo['DFT_Barrier'], df_tantillo_pred['DG_TS_tunn'])
    logger.info("Tantillo 4 ensemble of 230-neuron FFNN from scratch")
    logger.info(f'RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse_tantillo_ffnn} {mae_tantillo_ffnn} {r2_tantillo_ffnn}')
    logger_simple.info(f'RMSE, MAE and R^2 for NN with a learned-VB representation and 4 ensembles: {rmse_tantillo_ffnn} {mae_tantillo_ffnn} {r2_tantillo_ffnn}')
    if rmse_tantillo_ffnn > rmse_tantillo_lr:
        rmse, mae, r2 = rmse_tantillo_lr, mae_tantillo_lr, r2_tantillo_lr
    else:
        rmse, mae, r2 = rmse_tantillo_ffnn, mae_tantillo_ffnn, r2_tantillo_ffnn
    update_dataset(file_path=data_manager_file_path, dataset_name='tantillo', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)
    
    
    # omega dataset (DOI: https://doi.org/10.1021/acsomega.2c03252)
    logger.info('********************************')
    logger.info(f'======= OMEGA DATASET M1 hidden_size={hidden_size_M1} =======')
    features = ['q_reac0', 'qH_reac0', 'q_reac1', 's_reac1', 'q_prod0', 's_prod0', 'q_prod1', 'qH_prod1']
    run_surrogate(test_file='tmp/omega_data/species_reactivity_omega_dataset.csv', chk_path=checkpoint_path)
    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/omega_data/clean_data_omega.csv', 'G_act', 'tmp/omega_data/additional_data_omega.pkl')
    df_omega = pd.read_pickle('tmp/input_ffnn.pkl')
    df_train = df_omega.iloc[:240]
    df_train = df_train.loc[df_train['G_act'] != 'FALSE']
    df_test = df_omega.iloc[240:]
    df_train.to_pickle('tmp/input_ffnn.pkl')
    df_train = prepare_df(df_train, features)
    df_test = prepare_df(df_test, features)
    logger.info('Test set')
    rmse_omega_lr, mae_omega_lr, r2_omega_lr = get_accuracy_linear_regression(df_train, df_test, logger, 'G_act')
    parameters_rf = {'n_estimators': 300, 'max_features': 1, 'min_samples_leaf': 1}
    rmse_omega_rf, mae_omega_rf, r2_omega_rf = get_accuracy_rf_descriptors(df_train, df_test, logger, parameters_rf, 'G_act',random_state=random_state)
    
    logger_simple.info('**********OMEGA***********')
    logger_simple.info(f'RMSE, MAE, and R^2 for RF: {rmse_omega_rf} {mae_omega_rf} {r2_omega_rf}')

    df_train.to_csv('tmp/omega_data/train_valid_set.csv')
    df_test.to_csv('tmp/omega_data/test_set.csv')
    df_test.to_pickle('tmp/omega_data/test_set.pkl')
    run_cv(target_column='G_act', save_dir='tmp/cv_omega_TF_4', k_fold=10, ensemble_size=4, transfer_learning=True, test_set='tmp/omega_data/test_set.pkl', train_valid_set='tmp/omega_data/train_valid_set.csv', random_state=random_state, batch_size=24, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], trained_dir=pretrain_in_house_4)
    mae_omega_ffnn, rmse_omega_ffnn, r2_omega_ffnn = read_log('tmp/cv_omega_TF_4/ffn_train.log')
    logger.info("4 ensembles and transfer learning")
    logger.info(f'10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse_omega_ffnn} {mae_omega_ffnn} {r2_omega_ffnn}')
    logger_simple.info(f'**4** ensembles and transfer learning on in-house, 10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse_omega_ffnn} {mae_omega_ffnn} {r2_omega_ffnn}')
    if rmse_omega_ffnn > rmse_omega_rf:
        rmse, mae, r2 = rmse_omega_rf, mae_omega_rf, r2_omega_rf
    else:
        rmse, mae, r2 = rmse_omega_ffnn, mae_omega_ffnn, r2_omega_ffnn
    update_dataset(file_path=data_manager_file_path, dataset_name='omega', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)
    
    run_cv(target_column='G_act', save_dir='tmp/cv_omega_no_TF_4', k_fold=10, ensemble_size=4, test_set='tmp/omega_data/test_set.pkl', train_valid_set='tmp/omega_data/train_valid_set.csv', random_state=random_state, batch_size=24, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'])
    mae, rmse, r2 = read_log('tmp/cv_omega_no_TF_4/ffn_train.log')
    logger.info("4 ensembles")
    logger.info(f'10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse} {mae} {r2}')
    
    # Exp. Omega  selectivity.=========
    remove_folder('tmp/final_model_omega_4')
    run_train(save_dir='tmp/final_model_omega_4', data_path='tmp/input_ffnn.pkl', target_column='G_act', batch_size=24, trained_dir=pretrain_in_house_4, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], random_state=random_state)

    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/omega_data/clean_data_omega_selectivity.csv', 'gibbs', 'tmp/omega_data/additional_data_omega.pkl', 'input_ffnn_selectivity')
    df_selectivity = pd.read_pickle('tmp/input_ffnn_selectivity.pkl')
    df_selectivity.rename(columns={'gibbs': 'G_act'}, inplace=True)
    df_selectivity = prepare_df(df_selectivity, features)
    get_accuracy_linear_regression(df_train, df_selectivity, logger, 'G_act', print_pred=True, name_out='pred_selectivity_lm')
    rmse_selectivity_rf, mae_selectivity_rf, r2_selectivity_rf = get_accuracy_rf_descriptors(df_train, df_selectivity, logger, parameters_rf, 'G_act', print_pred=True, name_out='pred_selectivity_rf',random_state=random_state)
    logger_simple.info('**********EXP OMEGA SELECTIVITY**********')
    logger_simple.info(f'RMSE, MAE, and R^2 for RF: {rmse_selectivity_rf} {mae_selectivity_rf} {r2_selectivity_rf}')
    
    df_selectivity.to_pickle('tmp/input_ffnn_selectivity.pkl')
    df_selectivity.to_csv('tmp/input_ffnn_selectivity.csv')
    run_reactivity(trained_dir='tmp/final_model_omega_4/', target_column='G_act', ensemble_size=4, input_file='input_ffnn_selectivity.csv', features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], random_state=random_state)
    df_selectivity_pred = pd.read_csv('tmp/pred.csv')
    mae_selectivity_ffnn, rmse_selectivity_ffnn, r2_selectivity_ffnn = get_stats(df_selectivity['G_act'], df_selectivity_pred['DG_TS_tunn'])
    logger.info("Selectivity 4 ensemble")
    logger.info(f'RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse_selectivity_ffnn} {mae_selectivity_ffnn} {r2_selectivity_ffnn}')
    logger_simple.info(f'**4** ensembles and pre-trained on OMEGA, direct test RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse_selectivity_ffnn} {mae_selectivity_ffnn} {r2_selectivity_ffnn}')
    if rmse_selectivity_ffnn > rmse_selectivity_rf:
        rmse, mae, r2 = rmse_selectivity_rf, mae_selectivity_rf, r2_selectivity_rf
    else:
        rmse, mae, r2 = rmse_selectivity_ffnn, mae_selectivity_ffnn, r2_selectivity_ffnn
    update_dataset(file_path=data_manager_file_path, dataset_name='selectivity', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)

    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/omega_data/clean_data_omega_exp.csv', 'gibbs_exp', 'tmp/omega_data/additional_data_omega.pkl', output='input_ffnn_bietti')
    
    # cross-validation Hong data (DOI https://doi.org/10.1039/D1QO01325D) Photoredox HAT ^60
    logger.info('********************************')
    logger.info(f'======= HONG DATASET M1 hidden_size={hidden_size_M1} =======')
    df_hong = pd.read_csv('tmp/hong_data/training_hong_clean.csv', index_col=0)
    create_input_pred(df_hong, 'DG_TS')
    run_surrogate(chk_path=checkpoint_path)
    logger.info('Surrogate model done')
    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/reactivity_database_mapped.csv', 'DG_TS')

    run_cv('tmp/input_ffnn.pkl', 'DG_TS', 'tmp/cv_hong_4', 5, 4, batch_size=32, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], random_state=random_state)
    logger.info('CV done with 4 ensembles')
    logger.info('Results in tmp/cv_hong_4/ffn_train.log')
    mae_hong_ffnn, rmse_hong_ffnn, r2_hong_ffnn = read_log('tmp/cv_hong_4/ffn_train.log')
    logger.info(f'5-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation, all datapoints, 4 ensembles: {rmse_hong_ffnn} {mae_hong_ffnn} {r2_hong_ffnn}')
    logger_simple.info('**********HONG**********')
    logger_simple.info(f'5-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation, all datapoints, 4 ensembles and **no** transfer learning on in-house: {rmse_hong_ffnn} {mae_hong_ffnn} {r2_hong_ffnn}.')

    df_hong_desc = pd.read_pickle('tmp/input_ffnn.pkl')
    
    parameters_rf = {'n_estimators': 300, 'max_features': 0.9, 'min_samples_leaf': 1}
    
    rmse_hong_rf, mae_hong_rf, r2_hong_rf = get_cross_val_accuracy_rf_descriptors(df=df_hong_desc, logger=logger, n_fold=5, parameters=parameters_rf, target_column='DG_TS',random_state=random_state)
    logger_simple.info(f'5-fold CV RMSE, MAE and R^2 for RF: {rmse_hong_rf} {mae_hong_rf} {r2_hong_rf}')
    
    if rmse_hong_ffnn > rmse_hong_rf:
        rmse, mae, r2 = rmse_hong_rf, mae_hong_rf, r2_hong_rf
    else:
        rmse, mae, r2 = rmse_hong_ffnn, mae_hong_ffnn, r2_hong_ffnn
    update_dataset(file_path=data_manager_file_path, dataset_name='hong', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)
    
    remove_folder('tmp/final_model_hong_4')

    run_train(save_dir='tmp/final_model_hong_4', data_path='tmp/input_ffnn.pkl', target_column='DG_TS', batch_size=32, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], trained_dir=pretrain_in_house_4,random_state=random_state)
    
    # Exp.cumyloxyl ^62 Bietti
    run_cv(data_path='tmp/input_ffnn_bietti.pkl', target_column='gibbs_exp', save_dir='tmp/cv_hong_bietti_4', transfer_learning=True, batch_size=5, trained_dir='tmp/final_model_hong_4/', random_state=random_state, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'])
    mae, rmse, r2 = read_log('tmp/cv_hong_bietti_4/ffn_train.log')
    logger.info("4 ensembles and transfer learning on Bietti Set")
    logger.info(f'10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse} {mae} {r2}')
    logger_simple.info('**********BIETTI**********')
    logger_simple.info(f'**4** ensembles and transfer learning on Hong, 10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse} {mae} {r2}')
    update_dataset(file_path=data_manager_file_path, dataset_name='bietti', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)
    
    # RMechDB Dataset (No additioanl DFT used in this test)
    logger.info('********************************')
    logger.info(f'======= RMechDB DATASET M1 hidden_size={hidden_size_M1}=======')
    df_rmechdb = pd.read_pickle('tmp/rmechdb_data/clean_data_RMechDB.pkl')
    create_input_pred(df_rmechdb, 'DG_TS_tunn')
    run_surrogate(chk_path=checkpoint_path)
    logger.info('Surrogate model done')
    create_input_ffnn_atom_desc('tmp/preds_surrogate.pkl', 'tmp/reactivity_database_mapped.csv', 'DG_TS_tunn')
    
    batch_size = 64
    ensemble_size = 4
    
    run_cv(batch_size=batch_size, data_path='tmp/input_ffnn.pkl', save_dir='tmp/cv_rmechdb_data', random_state=random_state, ensemble_size=ensemble_size, transfer_learning=True, features=['s_prod0', 'q_reac1', 's_reac1', 'qH_reac0', 'qH_prod1', 'q_reac0', 'q_prod1', 'q_prod0'], trained_dir=pretrain_in_house_4)
    mae, rmse, r2 = read_log('tmp/cv_rmechdb_data/ffn_train.log')
    logger.info(f"{ensemble_size} ensemble(s), batch_size: {batch_size}, random_state: {random_state}")
    logger.info(f'<<pure>> 10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse} {mae} {r2}')
    logger_simple.info('**********RMECHDB**********')
    logger_simple.info(f'<<pure>> **4** ensembles and transfer learning on in-house (hidden size of FFNN is expected to be 2 by Javier, but now 200~230 seems better?), 10-fold CV RMSE, MAE and R^2 for NN with a learned-VB representation: {rmse} {mae} {r2}')
    update_dataset(file_path=data_manager_file_path, dataset_name='rmechdb', h=hidden_size_M1, rmse=rmse, mae=mae, r2=r2)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--random_state", default=0, type=int)
    args = parser.parse_args()
    
    reproduce(random_state=args.random_state)
