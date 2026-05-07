import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    """
    Temporal Block for TCN
    Consists of two dilated causal convolutions with residual connection
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class Chomp1d(nn.Module):
    """
    Remove padding from the right side of the input
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TN_CLASS_TCNModel(nn.Module):
    """
    Triplet Network with TCN backbone + Classification Head
    Outputs both feature vector (embedding) and classification logits
    """
    
    def __init__(self, trajectory_length=512, num_features=6, 
                 num_channels=[64, 128, 256], kernel_size=3, dropout=0.2,
                 embedding_dim=128, num_classes=7):
        """
        Initialize TN_CLASS_TCN model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_channels: List of channel sizes for TCN layers (default: [64, 128, 256])
            kernel_size: Kernel size for temporal convolutions (default: 3)
            dropout: Dropout rate (default: 0.2)
            embedding_dim: Dimension of output feature vector (default: 128)
            num_classes: Number of classes for classification (default: 7)
        """
        super(TN_CLASS_TCNModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        
        # TCN layers
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_features if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, 
                                     dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, 
                                     dropout=dropout)]
        
        self.tcn = nn.Sequential(*layers)
        
        # Global average pooling over the temporal dimension
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        # Embedding head: project to embedding_dim
        self.embedding_head = nn.Sequential(
            nn.Linear(num_channels[-1], embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Classification head: MLP for classification
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x, return_features=False):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
            return_features: If True, return both features and logits (default: False)
        
        Returns:
            If return_features=False: Classification logits of shape (batch_size, num_classes)
            If return_features=True: Tuple (features, logits) where features shape is (batch_size, embedding_dim)
        """
        # Reshape: (batch, trajectory_length, features) -> (batch, features, trajectory_length)
        x = x.transpose(1, 2)
        
        # TCN layers: (batch, features, trajectory_length) -> (batch, num_channels[-1], trajectory_length)
        x = self.tcn(x)
        
        # Global average pooling: (batch, num_channels[-1], trajectory_length) -> (batch, num_channels[-1], 1)
        x = self.adaptive_pool(x)
        
        # Flatten: (batch, num_channels[-1], 1) -> (batch, num_channels[-1])
        x = x.squeeze(-1)
        
        # Embedding head: (batch, num_channels[-1]) -> (batch, embedding_dim)
        features = self.embedding_head(x)
        
        # Classification head: (batch, embedding_dim) -> (batch, num_classes)
        logits = self.classifier(features)
        
        if return_features:
            return features, logits
        else:
            return logits





