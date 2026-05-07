import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.MBP_SNet import MBP_SNetModel

def create_model(model_name='MBP-SNet', trajectory_length=512, num_features=6, 
                 num_branches=3, num_prototypes=4, prototype_dim=128,
                 num_classes=7, num_channels=[64, 128, 256], dropout=0.2, alpha=0.5, num_heads=8, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('MBP-SNet')
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_branches: Number of parallel TCN branches (1-5)
        num_prototypes: Number of prototypes K
        prototype_dim: Dimension of each prototype D
        num_classes: Number of classes
        num_channels: List of channel sizes for TCN layers
        dropout: Dropout rate
        alpha: Weight for local component in fusion
        num_heads: Number of attention heads
        **kwargs: Additional model-specific parameters
    
    Returns:
        Model instance
    """
    if model_name == 'MBP-SNet':
        model = MBP_SNetModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_branches=num_branches,
            num_prototypes=num_prototypes,
            prototype_dim=prototype_dim,
            num_classes=num_classes,
            num_channels=num_channels,
            dropout=dropout,
            alpha=alpha,
            num_heads=num_heads
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model


