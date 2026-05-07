import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPModel(nn.Module):
    """
    MLP Model for Ship Type Classification from Voyage Report Features
    
    Input: (batch_size, 20) - 10 features + 10 masks
    Output: (batch_size, 7) - logits for 7 ship types
    """
    
    def __init__(self, input_dim=20, num_classes=7, hidden_dims=[128, 256, 128], dropout=0.3):
        """
        Initialize MLP model
        
        Parameters:
            input_dim: Input dimension (10 features + 10 masks = 20)
            num_classes: Number of ship type classes (default: 7)
            hidden_dims: List of hidden layer dimensions (default: [128, 256, 128])
            dropout: Dropout rate (default: 0.3)
        """
        super(MLPModel, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, 20)
        
        Returns:
            Output tensor of shape (batch_size, 7)
        """
        return self.mlp(x)

