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


class MultiScaleTCN(nn.Module):
    """
    Multi-scale TCN backbone with parallel branches
    Each branch uses different kernel sizes: {3, 9, 15, 21, 27}
    """
    def __init__(self, num_features=6, num_branches=3, num_channels=[64, 128, 256], dropout=0.2):
        """
        Parameters:
            num_features: Number of input features
            num_branches: Number of parallel branches (1-5)
            num_channels: List of channel sizes for each TCN layer
            dropout: Dropout rate
        """
        super(MultiScaleTCN, self).__init__()
        
        self.num_features = num_features
        self.num_branches = num_branches
        self.num_channels = num_channels
        
        # Available kernel sizes
        kernel_sizes = [3, 9, 15, 21, 27]
        selected_kernels = kernel_sizes[:num_branches]
        
        # Create parallel TCN branches
        self.branches = nn.ModuleList()
        for kernel_size in selected_kernels:
            branch = self._build_tcn_branch(num_features, kernel_size, num_channels, dropout)
            self.branches.append(branch)
        
        # Output channel size after concatenation
        self.out_channels = num_channels[-1] * num_branches
    
    def _build_tcn_branch(self, num_features, kernel_size, num_channels, dropout):
        """Build a single TCN branch"""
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
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass through multi-scale TCN
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch, trajectory_length, out_channels)
        """
        # Reshape: (batch, trajectory_length, features) -> (batch, features, trajectory_length)
        x = x.transpose(1, 2)
        
        # Process through each branch
        branch_outputs = []
        for branch in self.branches:
            branch_out = branch(x)  # (batch, num_channels[-1], trajectory_length)
            branch_outputs.append(branch_out)
        
        # Concatenate along channel dimension
        # (batch, num_channels[-1], trajectory_length) * num_branches -> 
        # (batch, num_channels[-1] * num_branches, trajectory_length)
        x = torch.cat(branch_outputs, dim=1)
        
        # Reshape back: (batch, channels, trajectory_length) -> (batch, trajectory_length, channels)
        x = x.transpose(1, 2)
        
        return x


class TCNMultiScaleModel(nn.Module):
    """
    Multi-scale TCN (Temporal Convolutional Network) Model for Ship Type Classification from Trajectory Data
    
    Input: (batch_size, trajectory_length, num_features)
    Output: (batch_size, num_classes) - logits for 7 ship types
    """
    
    def __init__(self, trajectory_length=512, num_features=6, num_classes=7,
                 num_branches=3, num_channels=[64, 128, 256], dropout=0.2):
        """
        Initialize Multi-scale TCN model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_classes: Number of ship type classes (default: 7)
            num_branches: Number of parallel TCN branches (default: 3, range: 1-5)
            num_channels: List of channel sizes for each TCN layer (default: [64, 128, 256])
            dropout: Dropout rate (default: 0.2)
        """
        super(TCNMultiScaleModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_branches = num_branches
        self.num_channels = num_channels
        self.dropout = dropout
        
        # Multi-scale TCN backbone
        self.backbone = MultiScaleTCN(
            num_features=num_features,
            num_branches=num_branches,
            num_channels=num_channels,
            dropout=dropout
        )
        
        # Global average pooling over the temporal dimension
        # After multi-scale TCN, output shape is (batch, trajectory_length, out_channels)
        # We'll use adaptive average pooling to get a fixed size output
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.out_channels, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Multi-scale TCN backbone
        # (batch, trajectory_length, num_features) -> (batch, trajectory_length, out_channels)
        x = self.backbone(x)
        
        # Global average pooling over temporal dimension
        # (batch, trajectory_length, out_channels) -> (batch, out_channels, trajectory_length)
        x = x.transpose(1, 2)
        # (batch, out_channels, trajectory_length) -> (batch, out_channels, 1)
        x = self.adaptive_pool(x)
        # Flatten: (batch, out_channels, 1) -> (batch, out_channels)
        x = x.squeeze(-1)
        
        # Classification: (batch, out_channels) -> (batch, num_classes)
        x = self.classifier(x)
        
        return x





