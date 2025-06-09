import numpy as np
from sklearn.model_selection import cross_validate, KFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.cross_decomposition import PLSRegression
from utils import utils
from data import generate_data

class predictor():
    def __init__(self, dataset:generate_data.Linear_1_n, config):
        
        self.dataset = dataset
        self.config = config
        # classification models architecture from ROGI source code
        self.models_rogi_classify = {
            'KNN': KNeighborsClassifier(), # neirest neighbor 
            'LR': LogisticRegression(random_state=42, max_iter=self.config['max_iter']), # linear model
            'RF': RandomForestClassifier(n_estimators=50, n_jobs=self.config['n_jobs'], random_state=42), # tree-based
            'SVC': SVC(random_state=42), # kernel method
            'MLP': MLPClassifier(random_state=42, max_iter=self.config['max_iter'], alpha=0.0001) # neural network
        }
        # regression models architecture from ROGI source code
        self.models_rogi_regress = {
            'KNN': KNeighborsRegressor(), # neirest neighbor 
            'PLS': PLSRegression(n_components=1), # linear model
            'RF': RandomForestRegressor(n_estimators=50, n_jobs=self.config['n_jobs'], random_state=42), # tree-based
            'SVR': SVR(), # kernel method
            'MLP': MLPRegressor(random_state=42, max_iter=self.config['max_iter'], alpha=0.0001), # neural network
            'LR': LinearRegression(), # linear model
        }

    def Cross_Validation_Classification(self): 
        #Using 10-Fold Cross Validation with standardization
        #In fact, ROGI does standardization by both StandardScaler() and _X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0)). It's said that `this involves some data leakage and slighly inflates performance, but it does not really matter here`

        #predicting - classification - evaluated by accuracy
        data = self.dataset.X
        Y = self.dataset.Y.flatten()
        for name, model in self.models_rogi_classify.items():
            cv = KFold(n_splits=self.config['K_Fold'], shuffle=False)
            cv_results = cross_validate(model, data, Y, cv=cv, scoring='accuracy', n_jobs=self.config['n_jobs'])
            accuracy = np.mean(cv_results['test_score'])
            utils.log(f"{name} Classification Accuracy", accuracy)
    
    def Cross_Validation_Regression(self): 
        #predicting - regression - evaluated by rmse
        data = self.dataset.X
        Y = self.dataset.Y.flatten()
        for name, model in self.models_rogi_regress.items():
            cv = KFold(n_splits=self.config['K_Fold'], shuffle=False)
            cv_results = cross_validate(model, data, Y, cv=cv, scoring='neg_mean_squared_error', n_jobs=self.config['n_jobs'])
            rmse = np.mean(np.sqrt(-cv_results['test_score']))
            utils.log(f"{name} Regression RMSE", rmse)
