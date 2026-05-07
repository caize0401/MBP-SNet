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


class LightweightTrajectoryAttention(nn.Module):
    """
    Lightweight trajectory self-attention combining local and global information
    H_output = α·H_local + (1-α)·H_global
    where α=0.5
    """
    def __init__(self, in_channels, alpha=0.5):
        """
        Parameters:
            in_channels: Input channel size
            alpha: Weight for local component (default: 0.5)
        """
        super(LightweightTrajectoryAttention, self).__init__()
        
        self.in_channels = in_channels
        self.alpha = alpha
        
        # Local: 1D depthwise conv + sigmoid gate
        self.local_conv = nn.Conv1d(
            in_channels, in_channels, 
            kernel_size=3, padding=1, 
            groups=in_channels  # Depthwise convolution
        )
        self.local_gate = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Global: Global average pooling + MLP (SE block style)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, in_channels)
        
        Returns:
            Output tensor of shape (batch, trajectory_length, in_channels)
        """
        # Local component
        # (batch, trajectory_length, channels) -> (batch, channels, trajectory_length)
        x_local = x.transpose(1, 2)
        x_local = self.local_conv(x_local)
        gate = self.local_gate(x_local)
        x_local = x_local * gate  # Gated output
        # (batch, channels, trajectory_length) -> (batch, trajectory_length, channels)
        x_local = x_local.transpose(1, 2)
        
        # Global component
        # (batch, trajectory_length, channels) -> (batch, channels, trajectory_length)
        x_global = x.transpose(1, 2)
        # Global average pooling: (batch, channels, trajectory_length) -> (batch, channels, 1)
        pooled = self.global_pool(x_global)
        # (batch, channels, 1) -> (batch, channels)
        pooled = pooled.squeeze(-1)
        # MLP: (batch, channels) -> (batch, channels)
        weights = self.global_mlp(pooled)
        # Expand: (batch, channels) -> (batch, trajectory_length, channels)
        x_global = x * weights.unsqueeze(1)
        
        # Fusion: α·H_local + (1-α)·H_global
        output = self.alpha * x_local + (1 - self.alpha) * x_global
        
        return output


class PrototypeHead(nn.Module):
    """
    Prototype Head that learns K behavior prototypes
    Outputs K prototype vectors for each sample
    """
    def __init__(self, in_channels, num_prototypes=4, prototype_dim=128):
        """
        Parameters:
            in_channels: Input channel size from backbone
            num_prototypes: Number of prototypes K (default: 4)
            prototype_dim: Dimension of each prototype vector D (default: 128)
        """
        super(PrototypeHead, self).__init__()
        
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim
        
        # Projection to prototype space
        # First reduce temporal dimension, then project to prototype space
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.prototype_proj = nn.Sequential(
            nn.Linear(in_channels, prototype_dim * num_prototypes),
            nn.ReLU(),
            nn.Linear(prototype_dim * num_prototypes, prototype_dim * num_prototypes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, in_channels)
        
        Returns:
            Prototypes tensor of shape (batch, num_prototypes, prototype_dim)
        """
        # Global average pooling over temporal dimension
        # (batch, trajectory_length, in_channels) -> (batch, in_channels, trajectory_length)
        x = x.transpose(1, 2)
        # (batch, in_channels, trajectory_length) -> (batch, in_channels, 1)
        x = self.temporal_pool(x)
        # (batch, in_channels, 1) -> (batch, in_channels)
        x = x.squeeze(-1)
        
        # Project to prototype space
        # (batch, in_channels) -> (batch, num_prototypes * prototype_dim)
        prototypes_flat = self.prototype_proj(x)
        
        # Reshape to (batch, num_prototypes, prototype_dim)
        prototypes = prototypes_flat.view(-1, self.num_prototypes, self.prototype_dim)
        
        return prototypes


class MBP_SNetModel(nn.Module):
    """
    MBP-SNet Model for Ship Type Classification
    Architecture: Multi-scale TCN + Lightweight Trajectory Attention + Prototype Head
    With class behavior prototypes table
    """
    
    def __init__(self, trajectory_length=512, num_features=6, 
                 num_branches=3, num_prototypes=4, prototype_dim=128,
                 num_classes=7, num_channels=[64, 128, 256], dropout=0.2, alpha=0.5):
        """
        Initialize MBP-SNet model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_branches: Number of parallel TCN branches (default: 3, range: 1-5)
            num_prototypes: Number of prototypes K (default: 4)
            prototype_dim: Dimension of each prototype D (default: 128)
            num_classes: Number of classes (default: 7)
            num_channels: List of channel sizes for TCN layers
            dropout: Dropout rate
            alpha: Weight for local component in attention (default: 0.5)
        """
        super(MBP_SNetModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_branches = num_branches
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim
        self.num_classes = num_classes
        
        # Multi-scale TCN backbone
        self.backbone = MultiScaleTCN(
            num_features=num_features,
            num_branches=num_branches,
            num_channels=num_channels,
            dropout=dropout
        )
        
        # Lightweight trajectory attention
        self.attention = LightweightTrajectoryAttention(
            in_channels=self.backbone.out_channels,
            alpha=alpha
        )
        
        # Prototype head
        self.prototype_head = PrototypeHead(
            in_channels=self.backbone.out_channels,
            num_prototypes=num_prototypes,
            prototype_dim=prototype_dim
        )
        
        # Class behavior prototypes table: (num_classes, K, D)
        self.class_prototypes = nn.Parameter(
            torch.randn(num_classes, num_prototypes, prototype_dim)
        )
        # Initialize with small random values
        nn.init.normal_(self.class_prototypes, mean=0.0, std=0.1)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
        
        Returns:
            Prototypes tensor of shape (batch_size, num_prototypes, prototype_dim)
        """
        # Backbone: Multi-scale TCN
        # (batch, trajectory_length, num_features) -> (batch, trajectory_length, out_channels)
        x = self.backbone(x)
        
        # Attention: Lightweight trajectory self-attention
        # (batch, trajectory_length, out_channels) -> (batch, trajectory_length, out_channels)
        x = self.attention(x)
        
        # Prototype head
        # (batch, trajectory_length, out_channels) -> (batch, num_prototypes, prototype_dim)
        prototypes = self.prototype_head(x)
        
        return prototypes
    
    def get_class_prototypes(self):
        """
        Get class behavior prototypes table
        
        Returns:
            Class prototypes tensor of shape (num_classes, num_prototypes, prototype_dim)
        """
        return self.class_prototypes


