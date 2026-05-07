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


class TN_to_classModel(nn.Module):
    """
    Classification Model with Multi-scale TCN + Lightweight Trajectory Attention
    Architecture: Multi-scale TCN + Lightweight Trajectory Attention + Classification Head
    """
    
    def __init__(self, trajectory_length=512, num_features=6, num_classes=7,
                 num_branches=3, num_channels=[64, 128, 256], dropout=0.2, alpha=0.5):
        """
        Initialize TN_to_class model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_classes: Number of classes (default: 7)
            num_branches: Number of parallel TCN branches (default: 3, range: 1-5)
            num_channels: List of channel sizes for TCN layers
            dropout: Dropout rate
            alpha: Weight for local component in attention (default: 0.5)
        """
        super(TN_to_classModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_branches = num_branches
        self.num_channels = num_channels
        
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
        
        # Global average pooling over temporal dimension
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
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
            Classification logits of shape (batch_size, num_classes)
        """
        # Backbone: Multi-scale TCN
        # (batch, trajectory_length, num_features) -> (batch, trajectory_length, out_channels)
        x = self.backbone(x)
        
        # Attention: Lightweight trajectory self-attention
        # (batch, trajectory_length, out_channels) -> (batch, trajectory_length, out_channels)
        x = self.attention(x)
        
        # Global average pooling over temporal dimension
        # (batch, trajectory_length, out_channels) -> (batch, out_channels, trajectory_length)
        x = x.transpose(1, 2)
        # (batch, out_channels, trajectory_length) -> (batch, out_channels, 1)
        x = self.temporal_pool(x)
        # (batch, out_channels, 1) -> (batch, out_channels)
        x = x.squeeze(-1)
        
        # Classification head
        # (batch, out_channels) -> (batch, num_classes)
        logits = self.classifier(x)
        
        return logits





