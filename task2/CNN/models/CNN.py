import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNModel(nn.Module):
    """
    CNN Model for Ship Type Classification from Trajectory Data
    
    Input: (batch_size, trajectory_length, 6)
    Output: (batch_size, 7) - logits for 7 ship types
    """
    
    def __init__(self, trajectory_length=512, num_features=6, num_classes=7):
        """
        Initialize CNN model
        
        Parameters:
            trajectory_length: Length of trajectory sequence
            num_features: Number of features per time step (default: 6)
            num_classes: Number of ship type classes (default: 7)
        """
        super(CNNModel, self).__init__()
        
        self.trajectory_length = trajectory_length
        self.num_features = num_features
        self.num_classes = num_classes
        
        # First convolutional block
        # Input: (batch, trajectory_length, num_features)
        # After conv1d: (batch, 64, trajectory_length)
        self.conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Second convolutional block
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=5,
            stride=2,
            padding=2
        )
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Third convolutional block
        self.conv3 = nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.bn3 = nn.BatchNorm1d(256)
        self.pool3 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Calculate flattened size after convolutions
        # After conv1 (stride=2): trajectory_length -> trajectory_length/2
        # After pool1 (stride=2): trajectory_length/2 -> trajectory_length/4
        # After conv2 (stride=2): trajectory_length/4 -> trajectory_length/8
        # After pool2 (stride=2): trajectory_length/8 -> trajectory_length/16
        # After conv3 (stride=2): trajectory_length/16 -> trajectory_length/32
        # After pool3 (stride=2): trajectory_length/32 -> trajectory_length/64
        # For trajectory_length=512: 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8
        # Final feature maps: 256 channels * (trajectory_length // 64) length
        self.flattened_size = 256 * (trajectory_length // 64)
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
            x: Input tensor of shape (batch_size, trajectory_length, num_features)
        
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Reshape: (batch, trajectory_length, features) -> (batch, features, trajectory_length)
        x = x.transpose(1, 2)
        
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Third conv block
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x

