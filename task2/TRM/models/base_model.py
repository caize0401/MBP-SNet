import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.Transformer import TransformerModel

def create_model(model_name='Transformer', trajectory_length=512, num_features=6, num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('Transformer', 'Transformer_v2', etc.)
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
            - d_model: Dimension of model (default: 128)
            - nhead: Number of attention heads (default: 8)
            - num_layers: Number of transformer encoder layers (default: 4)
            - dim_feedforward: Dimension of feedforward network (default: 512)
            - dropout: Dropout rate (default: 0.1)
    
    Returns:
        Model instance
    """
    if model_name == 'Transformer':
        model = TransformerModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_classes=num_classes,
            d_model=kwargs.get('d_model', 128),
            nhead=kwargs.get('nhead', 8),
            num_layers=kwargs.get('num_layers', 4),
            dim_feedforward=kwargs.get('dim_feedforward', 512),
            dropout=kwargs.get('dropout', 0.1)
        )
    elif model_name == 'Transformer_v2':
        # Placeholder for future Transformer_v2 model
        # from models.Transformer_v2 import TransformerModelV2
        # model = TransformerModelV2(...)
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model









