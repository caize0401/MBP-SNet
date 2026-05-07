import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.lightgbm_model import LightGBMModel

def create_model(model_name='LightGBM', num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('LightGBM', 'LightGBM_v2', etc.)
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
            - num_leaves: Number of leaves (default: 31)
            - learning_rate: Learning rate (default: 0.05)
            - feature_fraction: Feature fraction (default: 0.9)
            - bagging_fraction: Bagging fraction (default: 0.8)
            - bagging_freq: Bagging frequency (default: 5)
            - device_type: Device type 'cpu' or 'gpu' (default: 'cpu')
            - Other LightGBM parameters
    
    Returns:
        Model instance
    """
    if model_name == 'LightGBM':
        model = LightGBMModel(
            num_classes=num_classes,
            **kwargs
        )
    elif model_name == 'LightGBM_v2':
        # Placeholder for future LightGBM_v2 model
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model

