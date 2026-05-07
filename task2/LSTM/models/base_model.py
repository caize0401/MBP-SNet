import torch
import torch.nn as nn
import sys
from pathlib import Path
# Add parent directory to path for imports
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent.parent))
from models.LSTM import LSTMModel

def create_model(model_name='LSTM', trajectory_length=512, num_features=6, num_classes=7, **kwargs):
    """
    Create model instance
    
    Parameters:
        model_name: Model name ('LSTM', 'LSTM_v2', etc.)
        trajectory_length: Length of trajectory sequence
        num_features: Number of features per time step
        num_classes: Number of classes
        **kwargs: Additional model-specific parameters
            - hidden_size: Hidden size of LSTM (default: 128)
            - num_layers: Number of LSTM layers (default: 2)
            - dropout: Dropout rate (default: 0.2)
            - bidirectional: Whether to use bidirectional LSTM (default: True)
    
    Returns:
        Model instance
    """
    if model_name == 'LSTM':
        model = LSTMModel(
            trajectory_length=trajectory_length,
            num_features=num_features,
            num_classes=num_classes,
            hidden_size=kwargs.get('hidden_size', 128),
            num_layers=kwargs.get('num_layers', 2),
            dropout=kwargs.get('dropout', 0.2),
            bidirectional=kwargs.get('bidirectional', True)
        )
    elif model_name == 'LSTM_v2':
        # Placeholder for future LSTM_v2 model
        # from models.LSTM_v2 import LSTMModelV2
        # model = LSTMModelV2(...)
        raise NotImplementedError(f"Model {model_name} not implemented yet")
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model









