from argparse import Namespace

import torch
import torch.nn as nn

from .mpn import MPN
from .ffn import MultiReadout
from utilities.utils_nn import initialize_weights


class MoleculeModel(nn.Module):
    """A MoleculeModel is a model which contains a message passing network following by feed-forward layers."""

    def __init__(self):
        """
        Initializes the MoleculeModel.
        """
        super(MoleculeModel, self).__init__()


    def create_encoder(self, args: Namespace):
        """
        Creates the message passing encoder for the model.

        :param args: Arguments.
        """
        self.encoder = MPN(args)

    def create_ffn(self, args: Namespace):
        """
        Creates the feed-forward network for the model.

        :param args: Arguments.
        """
        # Create readout layers (several FFN)
        self.readout = MultiReadout(args, args.atom_targets, args.bond_targets, args.mol_targets,
                                    args.atom_constraints, args.bond_constraints)

    def forward(self, *input):
        """
        Runs the MoleculeModel on input.

        :param input: Input.
        :return: The output of the MoleculeModel.
        """
        output_all = self.readout(self.encoder(*input))
        # spin_densities: num_atoms * 1
        # charges_all_atom: num_atoms * 1
        # Buried_Vol, dG, frozen_dG: num_mols (=4, 2 reactants, 2 products) * 3 
        return output_all
    
    # by Emilien
    def forward_hidden_space(self, *input):
        """
        Return the hidden representation instead of the predicted descriptors.
        Return atom_hiddens, because bond_hiddens are None (No bond target given)
        """
        atom_hiddens, a_scope, bond_hiddens, b_scope, b2br, bond_types, charges, spin_densities = self.encoder(*input)
        
        """
        hidden space for every atom. Index starts from 0. The zero padding is removed.
        """
        self.atom_hiddens = atom_hiddens[1:]

        """
        hidden space for every mol (4 mols in total).
        """
        scope = a_scope
        _,b = atom_hiddens.shape
        hidden = torch.empty((len(a_scope),b), dtype=torch.float64)
        for i, (a_start, a_size) in enumerate(scope):
            mol_a_hidden = atom_hiddens[a_start:a_start+a_size]
            # NOTE mean of all the atoms is used to readout mol_target Buried_Vol, dG and frozen_dG.
            mol_hidden = torch.mean(mol_a_hidden, 0)
            hidden[i] = mol_hidden
        self.mol_hiddens = hidden

        return self.atom_hiddens, self.mol_hiddens

def build_model(args: Namespace) -> nn.Module:
    """
    Builds a MoleculeModel, which is a message passing neural network + feed-forward layers.

    :param args: Arguments.
    :return: A MoleculeModel containing the MPN encoder along with final linear layers with parameters initialized.
    """
    args.output_size = 1

    model = MoleculeModel()
    model.create_encoder(args)
    model.create_ffn(args)

    initialize_weights(model)

    return model
