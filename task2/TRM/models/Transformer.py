import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TransformerModel(nn.Module):
    """
    Transformer Model for Ship Type Classification from Trajectory Data
    
    Input: (batch_size, trajectory_length, num_features)
    Output: (batch_size, num_classes) - logits for 7 ship types
    """
    
    def __init__(self, trajectory_length=512, num_features=6, num_classes=7, 
                 d_model=128, nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1):
        """
        Initialize Transformer model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_classes: Number of ship type classes (default: 7)
            d_model: Dimension of model (default: 128)
            nhead: Number of attention heads (default: 8)
            num_layers: Number of transformer encoder layers (default: 4)
            dim_feedforward: Dimension of feedforward network (default: 512)
            dropout: Dropout rate (default: 0.1)
        """
        super(TransformerModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.d_model = d_model
        
        # Input projection: (num_features) -> (d_model)
        self.input_projection = nn.Linear(num_features, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, trajectory_length)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Input projection: (batch, seq_len, num_features) -> (batch, seq_len, d_model)
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoder: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        x = self.transformer_encoder(x)
        
        # Global average pooling: (batch, seq_len, d_model) -> (batch, d_model)
        x = x.mean(dim=1)
        
        # Classification: (batch, d_model) -> (batch, num_classes)
        x = self.classifier(x)
        
        return x


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer
    """
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        # Register as buffer (not a parameter, but part of model state)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Add positional encoding to input
        
        Parameters:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)









