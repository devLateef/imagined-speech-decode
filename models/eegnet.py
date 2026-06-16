"""
EEGNet implementation for EEG-based communication decoding
Based on Lawhern et al. 2018: EEGNet: A Compact Convolutional Network for EEG
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class EEGNet(nn.Module):
    """
    Standard EEGNet architecture.
    
    This is a compact convolutional neural network specifically designed for
    EEG-based brain-computer interfaces. It uses depthwise and separable
    convolutions to efficiently learn spatial and temporal features.
    
    Architecture:
    - Temporal convolution: Learns frequency filters
    - Depthwise convolution: Spatial filtering across channels
    - Separable convolution: Combined feature extraction
    - Classification head
    
    Args:
        n_channels: Number of EEG channels
        n_samples: Number of time samples
        n_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
        kernel_length: Length of temporal kernel (default: 64)
        f1: Number of temporal filters (default: 8)
        f2: Number of pointwise filters (default: 16)
        d: Depth multiplier (default: 2)
    
    Reference:
        Lawhern, V. J., et al. (2018). EEGNet: A compact convolutional network 
        for EEG-based brain-computer interfaces. Journal of Neural Engineering.
    """
    
    def __init__(self,
                 n_channels: int = 14,
                 n_samples: int = 128,
                 n_classes: int = 9,
                 dropout_rate: float = 0.5,
                 kernel_length: int = 64,
                 f1: int = 8,
                 f2: int = 16,
                 d: int = 2):
        super(EEGNet, self).__init__()
        
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes
        self.kernel_length = kernel_length
        
        # Block 1: Temporal convolution
        # Conv2D: (1, n_channels, n_samples) -> (f1, 1, n_samples)
        self.conv1 = nn.Conv2d(
            1, f1, (1, kernel_length), 
            padding=(0, kernel_length // 2), 
            bias=False
        )
        self.batchnorm1 = nn.BatchNorm2d(f1)
        self.activation1 = nn.ELU()
        
        # Block 2: Depthwise spatial convolution
        # Conv2D: (f1, 1, n_samples) -> (f1 * d, 1, n_samples)
        self.depthwise = nn.Conv2d(
            f1, f1 * d, (n_channels, 1), 
            groups=f1, bias=False
        )
        self.batchnorm2 = nn.BatchNorm2d(f1 * d)
        self.activation2 = nn.ELU()
        self.avgpool2 = nn.AvgPool2d((1, 4))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Block 3: Separable convolution
        self.separable = nn.Conv2d(
            f1 * d, f1 * d, (1, 16), 
            groups=f1 * d, bias=False
        )
        self.pointwise = nn.Conv2d(
            f1 * d, f2, (1, 1), bias=False
        )
        self.batchnorm3 = nn.BatchNorm2d(f2)
        self.activation3 = nn.ELU()
        self.avgpool3 = nn.AvgPool2d((1, 8))
        self.dropout3 = nn.Dropout(dropout_rate)
        
        # Calculate the size after convolutions
        self.flattened_size = self._calculate_flattened_size(n_channels, n_samples)
        
        # Classification head
        self.classifier = nn.Linear(self.flattened_size, n_classes)
        
    def _calculate_flattened_size(self, n_channels: int, n_samples: int) -> int:
        """Calculate the size after all convolutions and pooling."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            
            # Block 1
            x = self.conv1(dummy)
            x = self.avgpool2(x)
            
            # Block 2
            x = self.depthwise(x)
            x = self.avgpool2(x)
            
            # Block 3
            x = self.separable(x)
            x = self.pointwise(x)
            x = self.avgpool3(x)
            
            return x.view(1, -1).shape[1]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, channels, time)
        
        Returns:
            Logits of shape (batch, n_classes)
        """
        # Add channel dimension for Conv2D
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Block 1: Temporal convolution
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.activation1(x)
        x = self.avgpool2(x)
        
        # Block 2: Depthwise spatial convolution
        x = self.depthwise(x)
        x = self.batchnorm2(x)
        x = self.activation2(x)
        x = self.avgpool2(x)
        x = self.dropout2(x)
        
        # Block 3: Separable convolution
        x = self.separable(x)
        x = self.pointwise(x)
        x = self.batchnorm3(x)
        x = self.activation3(x)
        x = self.avgpool3(x)
        x = self.dropout3(x)
        
        # Classification
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classification for interpretability."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.activation1(x)
        x = self.avgpool2(x)
        
        x = self.depthwise(x)
        x = self.batchnorm2(x)
        x = self.activation2(x)
        x = self.avgpool2(x)
        
        x = self.separable(x)
        x = self.pointwise(x)
        x = self.batchnorm3(x)
        x = self.activation3(x)
        x = self.avgpool3(x)
        
        return x.view(x.size(0), -1)


class EEGNetv4(EEGNet):
    """
    EEGNetv4 - Improved version with skip connections.
    
    Adds residual connections to improve gradient flow and
    enable deeper architectures.
    """
    
    def __init__(self, *args, **kwargs):
        super(EEGNetv4, self).__init__(*args, **kwargs)
        
        # Override flattened size for skip connection
        self.flattened_size = self._calculate_flattened_size(
            self.n_channels, self.n_samples
        )
        
        # Skip connection projection if dimensions don't match
        self.skip_projection = nn.Linear(
            self.n_channels * self.n_samples,
            self.flattened_size
        )
        
        # Additional classifier layers for skip connection
        self.classifier = nn.Sequential(
            nn.Linear(self.flattened_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(kwargs.get('dropout_rate', 0.5)),
            nn.Linear(64, self.n_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connection."""
        # Store input for skip connection
        batch_size = x.size(0)
        skip_input = x.view(batch_size, -1)
        
        # Main path
        features = super().get_features(x)
        
        # Project skip connection
        skip_features = self.skip_projection(skip_input)
        
        # Concatenate main and skip features
        combined = torch.cat([features, skip_features], dim=1)
        
        # Classification
        return self.classifier(combined)


class TinyEEGNet(nn.Module):
    """
    Very lightweight EEGNet for edge deployment.
    
    Reduced number of parameters for real-time applications
    on embedded devices.
    
    Args:
        n_channels: Number of EEG channels
        n_samples: Number of time samples
        n_classes: Number of output classes
    """
    
    def __init__(self, n_channels: int = 8, n_samples: int = 128, n_classes: int = 9):
        super(TinyEEGNet, self).__init__()
        
        # Temporal conv
        self.temporal = nn.Sequential(
            nn.Conv1d(n_channels, 16, kernel_size=32, padding=16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Spatial conv
        self.spatial = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=8, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(32 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        x = self.spatial(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x