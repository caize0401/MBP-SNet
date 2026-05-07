import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.TCN import TCNModel

def create_model(model_name='TCN', trajectory_length=512, num_features=6, num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('TCN', 'TCN_v2', etc.)
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
            - num_channels: List of channel sizes for each TCN layer (default: [64, 128, 256])
            - kernel_size: Kernel size for temporal convolutions (default: 3)
            - dropout: Dropout rate (default: 0.2)
    
    Returns:
        Model instance
    """
    if model_name == 'TCN':
        model = TCNModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_classes=num_classes,
            num_channels=kwargs.get('num_channels', [64, 128, 256]),
            kernel_size=kwargs.get('kernel_size', 3),
            dropout=kwargs.get('dropout', 0.2)
        )
    elif model_name == 'TCN_v2':
        # Placeholder for future TCN_v2 model
        # from models.TCN_v2 import TCNModelV2
        # model = TCNModelV2(...)
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model








