import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.MBP_SNet import MBP_onePModel

def create_model(model_name='MBP-oneP', trajectory_length=512, num_features=6, 
                 num_branches=3, prototype_dim=128,
                 num_classes=7, num_channels=[64, 128, 256], dropout=0.2, alpha=0.5, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('MBP-oneP')
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_branches: Number of parallel TCN branches (1-5)
        prototype_dim: Dimension of prototype D
        num_classes: Number of classes
        num_channels: List of channel sizes for TCN layers
        dropout: Dropout rate
        alpha: Weight for local component in attention
        **kwargs: Additional model-specific parameters
    
    Returns:
        Model instance
    """
    if model_name == 'MBP-oneP':
        model = MBP_onePModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_branches=num_branches,
            prototype_dim=prototype_dim,
            num_classes=num_classes,
            num_channels=num_channels,
            dropout=dropout,
            alpha=alpha
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model


