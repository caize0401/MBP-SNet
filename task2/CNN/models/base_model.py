import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.CNN import CNNModel

def create_model(model_name='CNN', trajectory_length=512, num_features=6, num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('CNN', 'CNN_v2', etc.)
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
    
    Returns:
        Model instance
    """
    if model_name == 'CNN':
        model = CNNModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_classes=num_classes
        )
    elif model_name == 'CNN_v2':
        # Placeholder for future CNN_v2 model
        # from models.CNN_v2 import CNNModelV2
        # model = CNNModelV2(...)
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model

