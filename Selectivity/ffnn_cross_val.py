import os
import pickle

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, LearningRateScheduler
import numpy as np
import pandas as pd
from scipy.special import softmax

from tqdm import tqdm
from utils import wln_loss, regio_acc, lr_multiply_ratio

from FFNN.utils import parse_args

from predict_desc.predict_desc import predict_desc, reaction_to_reactants
from predict_desc.predict_desc_hidden import predict_desc_hidden

from FFNN.data_manager import create_logger_emilien, update_dataset
import random

args = parse_args(cross_val=True)

random.seed(args.random_state)
np.random.seed(args.random_state)
tf.random.set_seed(args.random_state)

logger = create_logger_emilien('10-fold.log')
logger.info('='*20)
data_name = args.data_path.split('/')[-1]
data_name = data_name.split('.')[0]
logger.info(f'{args.desc_hidden.upper()}-based FFNN on dataset {data_name}')

data_manager_file_path=f"{args.desc_hidden}_FFNN_{args.random_state}.pkl"

if args.desc_hidden == 'desc':
    from FFNN.data_loading import FFNN_DataLoader
    from FFNN.model import FFNN_PairwiseAtomClassifier
    dataloader, classifier = FFNN_DataLoader, FFNN_PairwiseAtomClassifier
    qmdf = predict_desc(args, normalize=False)
    from FFNN.utils import initialize_qm_descriptors
    from predict_desc.post_process import min_max_normalize
    
elif args.desc_hidden == 'hidden':
    from FFNN.data_loading_hidden import FFNN_DataLoader_hidden
    from FFNN.model_hidden import FFNN_PairwiseAtomClassifier_hidden
    dataloader, classifier = FFNN_DataLoader_hidden, FFNN_PairwiseAtomClassifier_hidden
    qmdf = predict_desc_hidden(args, normalize=False)
    from FFNN.utils_hidden import initialize_qm_descriptors_hidden as initialize_qm_descriptors
    from FFNN.post_process_hidden import min_max_normalize_hidden as min_max_normalize

df = pd.read_csv(args.data_path, index_col=0)
df = df.sample(frac=1, random_state=args.random_state)

# split df into k_fold groups
k_fold_arange = np.linspace(0, len(df), args.k_fold+1).astype(int)

score = []
for i in range(args.k_fold):
    test = df[k_fold_arange[i]:k_fold_arange[i+1]]
    valid = df[~df.reaction_id.isin(test.reaction_id)].sample(frac=1/(args.k_fold-1), random_state=args.random_state)
    train = df[~(df.reaction_id.isin(test.reaction_id) | df.reaction_id.isin(valid.reaction_id))]

    if args.sample:
        try:
            train = train.sample(n=args.sample, random_state=args.random_state)
        except Exception:
            pass

    train_rxn_id = train['reaction_id'].values
    train_smiles = train.rxn_smiles.str.split('>', expand=True)[0].values
    train_products = train.products_run.values

    valid_rxn_id = valid['reaction_id'].values
    valid_smiles = valid.rxn_smiles.str.split('>', expand=True)[0].values
    valid_products = valid.products_run.values

    train_reactants = reaction_to_reactants(train['rxn_smiles'].tolist())
    qmdf_temp, _ = min_max_normalize(qmdf.copy(), train_smiles=train_reactants)
    initialize_qm_descriptors(df=qmdf_temp)

    train_gen = dataloader(train_smiles, train_products, train_rxn_id, args.selec_batch_size)
    train_steps = np.ceil(len(train_smiles) / args.selec_batch_size).astype(int)

    valid_gen = dataloader(valid_smiles, valid_products, valid_rxn_id, args.selec_batch_size)
    valid_steps = np.ceil(len(valid_smiles) / args.selec_batch_size).astype(int)
    
    # for x, y in tqdm(train_gen, total=int(len(train_smiles) / args.selec_batch_size)):
    #     print('C_H_bond_core_mask', x[-1])

    model = classifier()
    opt = tf.keras.optimizers.Adam(lr=args.ini_lr, clipnorm=5)
    model.compile(
        optimizer=opt,
        loss=wln_loss,
        metrics=[
            regio_acc,
        ],
    )

    save_name = os.path.join(args.model_dir, 'best_model_{}.hdf5'.format(i))
    checkpoint = ModelCheckpoint(save_name, monitor='val_loss', save_best_only=True, save_weights_only=True)
    reduce_lr = LearningRateScheduler(lr_multiply_ratio(args.ini_lr, args.lr_ratio), verbose=1)

    callbacks = [checkpoint, reduce_lr]

    print('training the {}th iteration'.format(i))
    hist = model.fit_generator(
        train_gen, steps_per_epoch=train_steps, epochs=args.selec_epochs,
        validation_data=valid_gen, validation_steps=valid_steps,
        callbacks=callbacks,
        use_multiprocessing=True,
        workers=args.workers,
    )

    with open(os.path.join(args.model_dir, 'history_{}.pickle'.format(i)), 'wb') as hist_pickle:
        pickle.dump(hist.history, hist_pickle)

    model.load_weights(save_name)

    test_rxn_id = test['reaction_id'].values
    test_smiles = test.rxn_smiles.str.split('>', expand=True)[0].values
    test_products = test.products_run.values

    test_gen = dataloader(test_smiles, test_products, test_rxn_id, args.selec_batch_size, shuffle=False)
    test_steps = np.ceil(len(test_smiles) / args.selec_batch_size).astype(int)

    predicted = []
    for x, y in tqdm(test_gen, total=int(len(test_smiles) / args.selec_batch_size)):
        out = model.predict_on_batch(x)
        out = np.reshape(out, [-1])
        predicted_rxn = []
        for y_predicted, y_true in zip(out, y):
            if y_true == 1 and predicted_rxn:
                predicted_rxn = softmax(predicted_rxn)
                predicted.append(list(predicted_rxn))

            if y_true == 1:
                predicted_rxn = []

            predicted_rxn.append(y_predicted)

        predicted_rxn = softmax(predicted_rxn)
        predicted.append(list(predicted_rxn))

    test_predicted = pd.DataFrame({'rxn_id': test_rxn_id, 'predicted': predicted})
    test_predicted.to_csv(os.path.join(args.model_dir, 'test_predicted_{}.csv'.format(i)))

    success_rate = len(test_predicted[test_predicted.predicted.apply(lambda x: x[0] > max(x[1:]))])/len(test_predicted)
    score.append(success_rate)
    print('success rate for iter {}: {}'.format(i, success_rate))
    print(score)

print('success rate for {}-fold cross-validation: {}'.format(args.k_fold, np.mean(np.array(score))))
logger.info(f'Individual success rate for {args.k_fold} splits: {score}')
mean_score = np.mean(np.array(score))
logger.info(f'Avg success rate for {args.k_fold}-fold CV: {mean_score}')
logger.info('-')
update_dataset(file_path=data_manager_file_path, dataset_name=data_name, accuracy=mean_score)