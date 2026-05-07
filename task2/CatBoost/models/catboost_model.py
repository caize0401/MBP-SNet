import catboost as cb
import numpy as np
from pathlib import Path

class CatBoostModel:
    """
    CatBoost Model for Ship Type Classification
    """
    
    def __init__(self, num_classes=7, **params):
        """
        Initialize CatBoost model
        
        Parameters:
            num_classes: Number of classes (default: 7)
            **params: CatBoost parameters
        """
        self.num_classes = num_classes
        self.params = params
        self.model = None
    
    def train(self, X_train, y_train, X_val=None, y_val=None, **kwargs):
        """
        Train CatBoost model
        
        Parameters:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            **kwargs: Additional training parameters
        """
        # Default parameters
        task_type = kwargs.pop('task_type', 'CPU')
        default_params = {
            'loss_function': 'MultiClass',
            'classes_count': self.num_classes,
            'eval_metric': 'MultiClass',
            'iterations': 100,
            'learning_rate': 0.1,
            'depth': 6,
            'l2_leaf_reg': 3,
            'random_seed': 42,
            'verbose': False,
            'task_type': task_type  # 'CPU' or 'GPU'
        }
        
        # Extract verbose_eval from kwargs (not a CatBoostClassifier parameter)
        verbose_eval = kwargs.pop('verbose_eval', 10)
        
        # Update with user-provided parameters
        default_params.update(self.params)
        # Remove verbose_eval from kwargs if present
        kwargs.pop('verbose_eval', None)
        default_params.update(kwargs)
        
        # Create pool
        train_pool = cb.Pool(X_train, label=y_train)
        
        # Validation pool if provided
        val_pool = None
        if X_val is not None and y_val is not None:
            val_pool = cb.Pool(X_val, label=y_val)
        
        # Train
        self.model = cb.CatBoostClassifier(**default_params)
        
        # Fit with validation set if provided
        if val_pool is not None:
            self.model.fit(
                train_pool,
                eval_set=val_pool,
                early_stopping_rounds=kwargs.get('early_stopping_rounds', 10),
                verbose=verbose_eval,
                use_best_model=True
            )
        else:
            self.model.fit(
                train_pool,
                verbose=verbose_eval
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
        return self.model.predict_proba(X)
    
    def predict_classes(self, X):
        """
        Predict class labels
        
        Parameters:
            X: Features (n_samples, n_features)
        
        Returns:
            Class labels (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        pred = self.model.predict(X)
        # Ensure return is 1D numpy array of integers
        if isinstance(pred, np.ndarray):
            if pred.ndim > 1:
                pred = pred.flatten()
            return pred.astype(int)
        return np.array(pred, dtype=int)
    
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
        self.model = cb.CatBoostClassifier()
        self.model.load_model(filepath)

