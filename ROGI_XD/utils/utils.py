import wandb
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import squareform
from tabulate import tabulate
import random

def set_random_seed(config):
    seed = config['seed']
    random.seed(seed)  
    np.random.seed(seed)  

def log(name:str, value):
    if wandb.run:
        wandb.log({name: value})
    else:
        raise Exception("WandB not working")
    
def scatter_XY_log(X, Y, title, X_label, Y_label, if_log=True):
    if if_log:
        plt.scatter(X, Y)
        plt.title(title)
        plt.xlabel(X_label)
        plt.ylabel(Y_label)
        log(title, wandb.Image(plt))
        plt.close()

def compute_distance_matrix_and_log(X, if_log=False, title=''):
    n_data_points = X.shape[0]
    Dx = []
    for i in range(n_data_points):
        dist = np.array(np.linalg.norm(X[i] - X[i + 1:], axis=1)) #distance euclidean
        Dx.extend(list(dist))
    Dx = squareform(Dx/np.max(Dx)) #standardized max distance to 1.0, as ROGI source code does

    if if_log:
        plt.imshow(Dx, cmap='viridis', interpolation='nearest')
        plt.colorbar()
        plt.title(title)
        log(title, wandb.Image(plt))
        plt.close()

    return Dx

def visualize_matrix_and_log(M, if_log=True, title=''):
    if if_log:
        plt.imshow(M, cmap='viridis', interpolation='nearest')
        plt.colorbar()
        plt.title(title)
        log(title, wandb.Image(plt))
        plt.close()

def show_config(config:dict):
    # print('+==========Configs==========+')
    # for key, value in config.items():
    #     print('--', key, ': ', value)
    # print('+==========Configs==========+')
    print(tabulate(config.items(), headers=["Config", "Value"], tablefmt="grid"))

def avg_rogi(average_rogi, i, n_seed, score, name):
    #average ROGI along random seed
    if i == n_seed-1:
        average_rogi += score
        average_rogi = average_rogi/n_seed
        log(name, average_rogi)
        average_rogi = 0.
    else:
        average_rogi += score
    
    return average_rogi
