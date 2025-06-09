import tensorflow as tf
from tensorflow.keras import layers
import tensorflow.keras.backend as K
import sys
import numpy as np
import time


class FFNN_PairwiseAtomClassifier_hidden(tf.keras.Model):

    def __init__(self):
        super(FFNN_PairwiseAtomClassifier_hidden, self).__init__()
        
        self.ffnn_1 = layers.Dense(500, activation=K.relu, kernel_initializer=tf.random_normal_initializer(stddev=0.1), use_bias=False)
        self.ffnn_2 = layers.Dense(250, activation=K.relu, kernel_initializer=tf.random_normal_initializer(stddev=0.1), use_bias=False)
        self.ffnn_3 = layers.Dense(125, activation=K.relu, kernel_initializer=tf.random_normal_initializer(stddev=0.1), use_bias=False)
        self.reaction_score = layers.Dense(1, kernel_initializer=tf.random_normal_initializer(stddev=0.1))

        self.node_reshape = layers.Reshape((-1, 1))
        self.core_reshape = layers.Reshape((-1, 1))

    def call(self, inputs):
        # TODO core_bond_mask gives nothing now
        desc_qm_bond= inputs[0]
        atom_mask = inputs[1]
        core_atom_mask = inputs[2]
        desc_qm_atom= inputs[3]
        core_bond_mask = inputs[4]

        atom_mask = self.node_reshape(atom_mask)
        core_atom_mask = self.core_reshape(core_atom_mask)
        
        atom_hidden = self.ffnn_3(self.ffnn_2(self.ffnn_1(desc_qm_atom)))
        res_mol_hidden = K.sum(atom_hidden * atom_mask * core_atom_mask, axis=-2)
        reaction_score = self.reaction_score(res_mol_hidden)
        return reaction_score