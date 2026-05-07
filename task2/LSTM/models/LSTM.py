import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMModel(nn.Module):
    """
    LSTM Model for Ship Type Classification from Trajectory Data
    
    Input: (batch_size, trajectory_length, num_features)
    Output: (batch_size, num_classes) - logits for 7 ship types
    """
    
    def __init__(self, trajectory_length=512, num_features=6, num_classes=7,
                 hidden_size=128, num_layers=2, dropout=0.2, bidirectional=True):
        """
        Initialize LSTM model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_classes: Number of ship type classes (default: 7)
            hidden_size: Hidden size of LSTM (default: 128)
            num_layers: Number of LSTM layers (default: 2)
            dropout: Dropout rate (default: 0.2)
            bidirectional: Whether to use bidirectional LSTM (default: True)
        """
        super(LSTMModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # LSTM forward: (batch, seq_len, features) -> (batch, seq_len, hidden_size * num_directions)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the last output from LSTM (or concatenate forward and backward if bidirectional)
        # lstm_out shape: (batch, seq_len, hidden_size * num_directions)
        # Take the last time step output
        last_output = lstm_out[:, -1, :]  # (batch, hidden_size * num_directions)
        
        # Classification: (batch, hidden_size * num_directions) -> (batch, num_classes)
        output = self.classifier(last_output)
        
        return output









