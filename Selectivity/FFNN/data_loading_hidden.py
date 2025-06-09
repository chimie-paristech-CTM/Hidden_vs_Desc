# import tensorflow as tf
import os
import numpy as np
import pandas as pd
from tensorflow.keras.utils import Sequence
from random import shuffle
from FFNN.utils_hidden import get_bond_edits, smiles2ffnn_pr_hidden, pack1D, pack2D, pack2D_withidx, get_mask


class FFNN_DataLoader_hidden(Sequence):
    '''
    return: desc_qm_bond, atom_mask, core_atom_mask, desc_qm_atom, core_bond_mask
    '''
    def __init__(self, smiles, products, rxn_id, batch_size, shuffle=True, predict=False):
        self.smiles = smiles
        self.products = products
        self.rxn_id = rxn_id
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.atom_classes = {}
        self.predict = predict

        if self.predict:
            self.shuffle = False

        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.smiles) / self.batch_size))

    def __getitem__(self, index):
        smiles_tmp = self.smiles[index * self.batch_size:(index + 1) * self.batch_size]
        products_tmp = self.products[index * self.batch_size:(index + 1) * self.batch_size]
        rxn_id_tmp = self.rxn_id[index * self.batch_size:(index + 1) * self.batch_size]

        if not self.predict:
            x, y = self.__data_generation(smiles_tmp, products_tmp, rxn_id_tmp)
            return x, y
        else:
            x = self.__data_generation(smiles_tmp, products_tmp, rxn_id_tmp)
            return x

    def on_epoch_end(self):
        if self.shuffle == True:
            zipped = list(zip(self.smiles, self.products, self.rxn_id))
            shuffle(zipped)
            self.smiles, self.products, self.rxn_id = zip(*zipped)

    def __data_generation(self, smiles_tmp, products_tmp, rxn_id_tmp):
        prs_extend = []
        labels_extend = []

        rxn_id_extend = []
        for r, ps, rxn_id in zip(smiles_tmp, products_tmp, rxn_id_tmp):# products_tmp: one batch, ps: products of one reaction, p: one product of one reaction
            size = len(ps.split('.'))

            rxn_id_extend.extend([rxn_id]*size)
            prs_extend.extend([smiles2ffnn_pr_hidden(p, r, core_buffer=0) for p in ps.split('.')])
            labels_extend.extend([1] + [0] * (size - 1))

        rs_extends, smiles_extend = zip(*prs_extend)

        fatom_list, fatom_qm_list, fbond_list, gatom_list, gbond_list, nb_list, core_mask, C_H_core_mask = \
            zip(*rs_extends)
        res_ffnn_inputs = (pack2D(fbond_list), get_mask(fatom_list), pack1D(core_mask), pack2D(fatom_qm_list), pack1D(C_H_core_mask))
        # desc_qm_bond, atom_mask, core_atom_mask, desc_qm_atom, core_bond_mask
        if self.predict:
            return res_ffnn_inputs
        else:
            return res_ffnn_inputs, np.array(labels_extend).astype('int32')
