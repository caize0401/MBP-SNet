import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.catboost_model import CatBoostModel

def create_model(model_name='CatBoost', num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('CatBoost', 'CatBoost_v2', etc.)
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
            - iterations: Number of iterations (default: 100)
            - learning_rate: Learning rate (default: 0.1)
            - depth: Depth of trees (default: 6)
            - l2_leaf_reg: L2 regularization (default: 3)
            - task_type: Task type 'CPU' or 'GPU' (default: 'CPU')
            - Other CatBoost parameters
    
    Returns:
        Model instance
    """
    if model_name == 'CatBoost':
        model = CatBoostModel(
            num_classes=num_classes,
            **kwargs
        )
    elif model_name == 'CatBoost_v2':
        # Placeholder for future CatBoost_v2 model
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model

