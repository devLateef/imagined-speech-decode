"""
Hybrid CNN-RNN model for EEG-based communication intent decoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class HybridCNNRNN(nn.Module):
    """
    Hybrid CNN-RNN architecture for imagined speech decoding
    
    Architecture:
    - CNN: Spatial feature extraction from EEG channels
    - RNN (GRU): Temporal dependency modeling
    - Attention: Focus on relevant time points
    """
    
    def __init__(self,
                 n_channels: int = 14,
                 n_samples: int = 128,
                 n_classes: int = 9,
                 cnn_channels: int = 64,
                 rnn_hidden: int = 128,
                 dropout_rate: float = 0.3):
        super(HybridCNNRNN, self).__init__()
        
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes
        
        # CNN Feature Extractor (Spatial)
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32)
        )
        
        # RNN for Temporal Processing
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=rnn_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=True
        )
        
        # Attention Mechanism
        self.attention = nn.Sequential(
            nn.Linear(rnn_hidden * 2, rnn_hidden),
            nn.Tanh(),
            nn.Linear(rnn_hidden, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(rnn_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, n_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: EEG data of shape (batch, channels, time)
            
        Returns:
            logits: Classification logits
        """
        # CNN feature extraction
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Prepare for RNN: (batch, time, features)
        x = x.transpose(1, 2)
        
        # RNN for temporal dependencies
        rnn_out, _ = self.gru(x)
        
        # Attention mechanism
        attention_weights = self.attention(rnn_out)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Weighted sum
        context = (rnn_out * attention_weights).sum(dim=1)
        
        # Classification
        logits = self.classifier(context)
        
        return logits
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Extract attention weights for interpretability"""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.transpose(1, 2)
        rnn_out, _ = self.gru(x)
        attention_weights = self.attention(rnn_out)
        return F.softmax(attention_weights, dim=1)


class SimpleEEGNet(nn.Module):
    """
    Simplified EEGNet for faster training
    """
    
    def __init__(self,
                 n_channels: int = 14,
                 n_samples: int = 128,
                 n_classes: int = 9,
                 dropout_rate: float = 0.3):
        super(SimpleEEGNet, self).__init__()
        
        # Temporal convolution
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, 16, (1, 32), padding=(0, 16), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout_rate)
        )
        
        # Spatial convolution
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(16, 32, (n_channels, 1), groups=16, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout_rate)
        )
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, (1, 16), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 8)),
            nn.Dropout(dropout_rate)
        )
        
        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            dummy = self.temporal_conv(dummy)
            dummy = self.spatial_conv(dummy)
            dummy = self.features(dummy)
            flattened_size = dummy.view(1, -1).shape[1]
        
        # Classifier
        self.classifier = nn.Linear(flattened_size, n_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x