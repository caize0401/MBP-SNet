import lightgbm as lgb
import numpy as np
from pathlib import Path

class LightGBMModel:
    """
    LightGBM Model for Ship Type Classification
    """
    
    def __init__(self, num_classes=7, **params):
        """
        Initialize LightGBM model
        
        Parameters:
            num_classes: Number of classes (default: 7)
            **params: LightGBM parameters
        """
        self.num_classes = num_classes
        self.params = params
        self.model = None
    
    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """
        Train LightGBM model
        
        Parameters:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            **kwargs: Additional training parameters
        """
        # Default parameters
        device_type = kwargs.pop('device_type', 'cpu')
        default_params = {
            'objective': 'multiclass',
            'num_class': self.num_classes,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': 0,
            'device': device_type  # 'cpu' or 'gpu'
        }
        
        # Update with user-provided parameters
        default_params.update(self.params)
        default_params.update(kwargs)
        
        # Create dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # Validation dataset if provided
        valid_sets = [train_data]
        valid_names = ['train']
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            valid_sets.append(val_data)
            valid_names.append('valid')
        
        # Train
        self.model = lgb.train(
            default_params,
            train_data,
            valid_sets=valid_sets,
            valid_names=valid_names,
            num_boost_round=kwargs.get('num_boost_round', 100),
            callbacks=[
                lgb.early_stopping(stopping_rounds=kwargs.get('early_stopping_rounds', 10)),
                lgb.log_evaluation(period=kwargs.get('log_evaluation_period', 10))
            ] if X_val is not None else [
                lgb.log_evaluation(period=kwargs.get('log_evaluation_period', 10))
            ]
        )
    
    def predict(self, X):
        """
        Predict class probabilities
        
        Parameters:
            X: Features (n_samples, n_features)
        
        Returns:
            Probabilities (n_samples, num_classes)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        return self.model.predict(X, num_iteration=self.model.best_iteration)
    
    def predict_classes(self, X):
        """
        Predict class labels
        
        Parameters:
            X: Features (n_samples, n_features)
        
        Returns:
            Class labels (n_samples,)
        """
        probs = self.predict(X)
        return np.argmax(probs, axis=1)
    
    def save_model(self, filepath):
        """
        Save model to file
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        self.model.save_model(filepath)
    
    def load_model(self, filepath):
        """
        Load model from file
        """
        self.model = lgb.Booster(model_file=filepath)




