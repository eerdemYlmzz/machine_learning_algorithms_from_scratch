

import numpy as np
class linear_regression:
    def __init__(self,lr=0.001,n_iters=1000):
        self.lr=lr
        self.n_iters=n_iters
        self.weights=None
        self.bias=None

   #for training
    def fit(self,X,y):
        n_samples,n_features=X.shape
        self.weights=np.zeros(n_features)
        self.bias=0

        for _ in range(self.n_iters):
            y_pred=np.dot(X,self.weights)+self.bias
            dw = (1/n_samples) * np.dot(X.T, (y_pred-y)) * 2
            db = (1/n_samples) * np.sum(y_pred-y) * 2
            

            self.weights=self.weights-self.lr*dw
            self.bias=self.bias-self.lr*db





   #for inference
    def predict(self,X):
     y_pred=np.dot(X,self.weights)+self.bias
     return y_pred





