import numpy as np
from utils import utils
from roughness_index import rogi_xd
from roughness_index.rogi_xd_utils import IntegrationDomain
import wandb


class Linear_1_n:
    '''
    Y ~ U(0,1) \n
    X_1 = 1/2 * (Y-1) + N(0,sigma) \n
    X_2, ..., X_n ~ N(0,sigma') \n
    '''
    def __init__(self, config):
        self.wandb_init(config)

        self.config = config
        self.Y = np.random.rand(self.config['n_data_points'], 1) #Continuous labels, of shape (n,1)

        X_1_perturbation = np.random.normal(loc=0, scale=self.config['noise_magnitude_X_1'], size=(self.config['n_data_points'], 1))
        X_1 = (self.Y-1)/2 + X_1_perturbation #only one useful feature
        self.X_1 = X_1

        #Noise features for X_2 to X_n
        Noise = np.random.normal(loc=0, scale=self.config['noise_magnitude_X'], size=(self.config['n_data_points'], self.config['n_noise_dim']))
        #all input features
        self.X = np.concatenate((X_1, Noise), axis=1)

        self.Distance_Matrix() #NOTE Dx is already divided by max_dist.
        self.ROGI_XD_score()

    def wandb_init(self, config):
        wandb.init(project=config['project'], group=config['group'], name=f"Linear_1_n@ {chr(963)}: {config['noise_magnitude_X_1']}, {chr(963)}': {config['noise_magnitude_X']}, n: {config['n_noise_dim']}", config=config, notes = config['notes'], tags=config['tag'])

    def Distance_Matrix(self):
        self.Dx = utils.compute_distance_matrix_and_log(self.X, if_log=self.config['if_log_image'], title='Dx: distances using all features')
        # self.Dx_1 = utils.compute_distance_matrix_and_log(self.X_1, if_log=self.config['if_log_image'], title='Dx_1: distances using only X_1')

    
    def ROGI_XD_score(self):
        self.rogi_xd_score = rogi_xd.rogi(Dx=self.Dx, y=self.Y, domain=IntegrationDomain.LOG_CLUSTER_RATIO) 
        # NOTE THRESHOLD for ROGI, LOG_CLUSTER_RATIO for ROGI-XD
        utils.log("ROGI-XD_Score", self.rogi_xd_score)



class Simple:
    '''
    a: (0,0), 0
    b: (1,0), 0
    c: (0,2), 1
    '''
    def __init__(self, config):
        self.config = config
        self.Y = np.array([0,0,1]*1000)
        self.X = np.array([[0.1,0.1],[1.,0.1],[0.1,2.]]*1000)
        self.wandb_init(config)

    def wandb_init(self, config):
        wandb.init(project=config['project'], group=config['group'], name=f"Simple-abc", config=config, notes = config['notes'], tags=config['tag'])