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


class SelfAttention(nn.Module):
    """
    Self-Attention mechanism for global feature extraction
    """
    def __init__(self, in_channels, num_heads=8, dropout=0.1):
        """
        Parameters:
            in_channels: Input channel size
            num_heads: Number of attention heads (default: 8)
            dropout: Dropout rate
        """
        super(SelfAttention, self).__init__()
        
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        
        assert in_channels % num_heads == 0, "in_channels must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(in_channels, in_channels)
        self.k_proj = nn.Linear(in_channels, in_channels)
        self.v_proj = nn.Linear(in_channels, in_channels)
        
        self.out_proj = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, in_channels)
        
        Returns:
            Output tensor of shape (batch, trajectory_length, in_channels)
        """
        batch_size, seq_len, in_channels = x.shape
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (batch, seq_len, in_channels)
        K = self.k_proj(x)  # (batch, seq_len, in_channels)
        V = self.v_proj(x)  # (batch, seq_len, in_channels)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (batch, num_heads, seq_len, seq_len)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)  # (batch, num_heads, seq_len, head_dim)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous()  # (batch, seq_len, num_heads, head_dim)
        attn_output = attn_output.view(batch_size, seq_len, in_channels)  # (batch, seq_len, in_channels)
        
        # Output projection
        output = self.out_proj(attn_output)  # (batch, seq_len, in_channels)
        
        return output


class ParallelFeatureExtractor(nn.Module):
    """
    Parallel feature extraction: TCN (local) and Self-Attention (global)
    H_out = α·H_local + (1-α)·H_global
    """
    def __init__(self, num_features=6, num_branches=3, num_channels=[64, 128, 256], 
                 dropout=0.2, alpha=0.5, num_heads=8):
        """
        Parameters:
            num_features: Number of input features
            num_branches: Number of parallel TCN branches
            num_channels: List of channel sizes for TCN layers
            dropout: Dropout rate
            alpha: Weight for local component (default: 0.5)
            num_heads: Number of attention heads (default: 8)
        """
        super(ParallelFeatureExtractor, self).__init__()
        
        self.alpha = alpha
        
        # TCN for local features
        self.tcn = MultiScaleTCN(
            num_features=num_features,
            num_branches=num_branches,
            num_channels=num_channels,
            dropout=dropout
        )
        
        # Self-Attention for global features
        # Ensure attention input channels are divisible by num_heads
        tcn_out_channels = self.tcn.out_channels
        # Adjust to nearest multiple of num_heads
        attn_in_channels = ((tcn_out_channels + num_heads - 1) // num_heads) * num_heads
        
        # Project input to attention dimension
        self.attn_proj = nn.Linear(num_features, attn_in_channels)
        self.self_attention = SelfAttention(
            in_channels=attn_in_channels,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Project attention output back to TCN output dimension for fusion
        self.attn_out_proj = nn.Linear(attn_in_channels, tcn_out_channels)
        
        self.out_channels = tcn_out_channels
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch, trajectory_length, out_channels)
        """
        # TCN: local features
        h_local = self.tcn(x)  # (batch, trajectory_length, out_channels)
        
        # Self-Attention: global features
        x_proj = self.attn_proj(x)  # (batch, trajectory_length, attn_in_channels)
        h_global_attn = self.self_attention(x_proj)  # (batch, trajectory_length, attn_in_channels)
        h_global = self.attn_out_proj(h_global_attn)  # (batch, trajectory_length, out_channels)
        
        # Feature fusion
        h_out = self.alpha * h_local + (1 - self.alpha) * h_global  # (batch, trajectory_length, out_channels)
        
        return h_out


class PrototypeHead(nn.Module):
    """
    Prototype Head that learns K behavior prototypes and soft weights
    Outputs K prototype vectors and K soft weights for each sample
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
        
        # Lightweight mapping function for soft weights
        # Maps H_out to K soft weights
        self.weight_proj = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, num_prototypes),
            nn.Softmax(dim=-1)  # Ensure weights sum to 1
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch, trajectory_length, in_channels) - H_out
        
        Returns:
            prototypes: Prototypes tensor of shape (batch, num_prototypes, prototype_dim)
            weights: Soft weights tensor of shape (batch, num_prototypes)
        """
        # Global average pooling over temporal dimension
        # (batch, trajectory_length, in_channels) -> (batch, in_channels, trajectory_length)
        x_pooled = x.transpose(1, 2)
        # (batch, in_channels, trajectory_length) -> (batch, in_channels, 1)
        x_pooled = self.temporal_pool(x_pooled)
        # (batch, in_channels, 1) -> (batch, in_channels)
        x_pooled = x_pooled.squeeze(-1)
        
        # Project to prototype space
        # (batch, in_channels) -> (batch, num_prototypes * prototype_dim)
        prototypes_flat = self.prototype_proj(x_pooled)
        
        # Reshape to (batch, num_prototypes, prototype_dim)
        prototypes = prototypes_flat.view(-1, self.num_prototypes, self.prototype_dim)
        
        # Generate soft weights from H_out
        # (batch, in_channels) -> (batch, num_prototypes)
        weights = self.weight_proj(x_pooled)
        
        return prototypes, weights


class MBP_SNetModel(nn.Module):
    """
    MBP-SNet Model for Ship Type Classification
    Architecture: Parallel TCN + Self-Attention → Feature Fusion → Prototype Head
    With class behavior prototypes table and weighted distance calculation
    """
    
    def __init__(self, trajectory_length=512, num_features=6, 
                 num_branches=3, num_prototypes=4, prototype_dim=128,
                 num_classes=7, num_channels=[64, 128, 256], dropout=0.2, alpha=0.5, num_heads=8):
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
            alpha: Weight for local component in fusion (default: 0.5)
            num_heads: Number of attention heads (default: 8)
        """
        super(MBP_SNetModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_branches = num_branches
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim
        self.num_classes = num_classes
        
        # Parallel feature extraction: TCN + Self-Attention
        self.feature_extractor = ParallelFeatureExtractor(
            num_features=num_features,
            num_branches=num_branches,
            num_channels=num_channels,
            dropout=dropout,
            alpha=alpha,
            num_heads=num_heads
        )
        
        # Prototype head (outputs prototypes and soft weights)
        self.prototype_head = PrototypeHead(
            in_channels=self.feature_extractor.out_channels,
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
            prototypes: Prototypes tensor of shape (batch_size, num_prototypes, prototype_dim)
            weights: Soft weights tensor of shape (batch_size, num_prototypes)
        """
        # Parallel feature extraction: TCN + Self-Attention
        # (batch, trajectory_length, num_features) -> (batch, trajectory_length, out_channels)
        h_out = self.feature_extractor(x)
        
        # Prototype head
        # (batch, trajectory_length, out_channels) -> (batch, num_prototypes, prototype_dim), (batch, num_prototypes)
        prototypes, weights = self.prototype_head(h_out)
        
        return prototypes, weights
    
    def get_class_prototypes(self):
        """
        Get class behavior prototypes table
        
        Returns:
            Class prototypes tensor of shape (num_classes, num_prototypes, prototype_dim)
        """
        return self.class_prototypes

