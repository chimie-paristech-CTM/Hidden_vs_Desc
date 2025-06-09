from utils.parse import parse_args
import wandb
from model.predictor import predictor
import numpy as np
from utils import utils
from data import generate_data

def main(config):

    utils.set_random_seed(config)

    utils.show_config(config)

    dataset = generate_data.Linear_1_n(config=config)

    model = predictor(dataset, config)
    model.Cross_Validation_Regression()

    wandb.finish()
    
if __name__ == '__main__':
    args = parse_args()
    config = vars(args)
    main(config)