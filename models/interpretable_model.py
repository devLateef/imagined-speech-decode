"""
Interpretable EEG model with built-in attention mechanisms for explainability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any


class SpatialAttentionLayer(nn.Module):
    """
    Spatial attention mechanism for EEG channels.
    
    Learns which EEG channels (electrodes) are most important
    for the current prediction task.
    
    Args:
        n_channels: Number of input channels
        attention_dim: Dimension of attention features
    """
    
    def __init__(self, n_channels: int, attention_dim: int = 32):
        super(SpatialAttentionLayer, self).__init__()
        
        self.n_channels = n_channels
        
        # Learnable spatial attention weights
        self.spatial_weights = nn.Parameter(torch.ones(1, n_channels, 1))
        
        # Optional: Learn complex attention through MLP
        self.attention_mlp = nn.Sequential(
            nn.Linear(n_channels, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, n_channels)
        )
        
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch, channels, time)
        
        Returns:
            attended: Attention-weighted features
            attention_weights: Spatial attention weights
        """
        # Option 1: Learnable weights
        # weights = self.softmax(self.spatial_weights)
        
        # Option 2: Learnable MLP attention
        # Aggregate over time
        x_pooled = x.mean(dim=2)  # (batch, channels)
        attention_weights = self.attention_mlp(x_pooled)
        attention_weights = self.softmax(attention_weights).unsqueeze(2)
        
        # Apply attention
        attended = x * attention_weights
        
        return attended, attention_weights.squeeze(2)


class TemporalAttentionLayer(nn.Module):
    """
    Temporal attention mechanism for EEG time points.
    
    Learns which time segments are most important for
    the current prediction.
    
    Args:
        n_timepoints: Number of time samples
        attention_dim: Dimension of attention features
    """
    
    def __init__(self, n_timepoints: int, attention_dim: int = 32):
        super(TemporalAttentionLayer, self).__init__()
        
        self.n_timepoints = n_timepoints
        
        # Temporal attention through position encoding
        self.position_encoding = nn.Parameter(torch.randn(1, 1, n_timepoints))
        
        self.attention_mlp = nn.Sequential(
            nn.Linear(n_timepoints, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, n_timepoints)
        )
        
        self.softmax = nn.Softmax(dim=2)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch, channels, time)
        
        Returns:
            attended: Attention-weighted features
            attention_weights: Temporal attention weights
        """
        # Aggregate over channels
        x_pooled = x.mean(dim=1)  # (batch, time)
        
        # Compute attention weights
        attention_weights = self.attention_mlp(x_pooled)
        attention_weights = self.softmax(attention_weights).unsqueeze(1)
        
        # Apply attention
        attended = x * attention_weights
        
        return attended, attention_weights


class InterpretableEEGModel(nn.Module):
    """
    EEG model with built-in interpretability features.
    
    This model includes attention mechanisms that provide
    self-explanations about which channels and time points
    were important for the prediction.
    
    Architecture:
    1. Temporal convolution layers
    2. Spatial attention (which channels matter)
    3. Temporal attention (when in time matters)
    4. Feature extraction
    5. Classification
    
    Args:
        n_channels: Number of EEG channels
        n_samples: Number of time samples
        n_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
        use_spatial_attention: Enable spatial attention
        use_temporal_attention: Enable temporal attention
    """
    
    def __init__(self,
                 n_channels: int = 14,
                 n_samples: int = 128,
                 n_classes: int = 9,
                 dropout_rate: float = 0.3,
                 use_spatial_attention: bool = True,
                 use_temporal_attention: bool = True):
        super(InterpretableEEGModel, self).__init__()
        
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes
        self.use_spatial_attention = use_spatial_attention
        self.use_temporal_attention = use_temporal_attention
        
        # Temporal feature extraction
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=32, padding=16),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Spatial attention (explains which channels matter)
        if use_spatial_attention:
            self.spatial_attention = SpatialAttentionLayer(32, attention_dim=16)
        else:
            self.spatial_attention = None
        
        # Deep feature extraction
        self.feature_conv = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=16, padding=8),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Temporal attention (explains when matters)
        if use_temporal_attention:
            # Calculate current time dimension
            current_time = n_samples // 4  # After two max pools
            self.temporal_attention = TemporalAttentionLayer(current_time, attention_dim=16)
        else:
            self.temporal_attention = None
        
        # Final feature extraction
        self.features = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=8, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        
        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, n_channels, n_samples)
            dummy = self.temporal_conv(dummy)
            if self.use_spatial_attention and self.spatial_attention is not None:
                dummy, _ = self.spatial_attention(dummy)
            dummy = self.feature_conv(dummy)
            if self.use_temporal_attention and self.temporal_attention is not None:
                dummy, _ = self.temporal_attention(dummy)
            dummy = self.features(dummy)
            flattened_size = dummy.view(1, -1).shape[1]
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(flattened_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, n_classes)
        )
        
        # Store attention weights for interpretation
        self.last_spatial_weights = None
        self.last_temporal_weights = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with attention tracking.
        
        Args:
            x: Input tensor of shape (batch, channels, time)
        
        Returns:
            Logits of shape (batch, n_classes)
        """
        # Temporal convolution
        x = self.temporal_conv(x)
        
        # Spatial attention
        if self.use_spatial_attention and self.spatial_attention is not None:
            x, spatial_weights = self.spatial_attention(x)
            self.last_spatial_weights = spatial_weights
        
        # Feature extraction
        x = self.feature_conv(x)
        
        # Temporal attention
        if self.use_temporal_attention and self.temporal_attention is not None:
            x, temporal_weights = self.temporal_attention(x)
            self.last_temporal_weights = temporal_weights
        
        # Final features
        x = self.features(x)
        
        # Classification
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x
    
    def get_attention_weights(self) -> Dict[str, Optional[torch.Tensor]]:
        """
        Get the attention weights from the last forward pass.
        
        Returns:
            Dictionary with 'spatial_attention' and 'temporal_attention'
        """
        return {
            'spatial_attention': self.last_spatial_weights,
            'temporal_attention': self.last_temporal_weights
        }
    
    def get_channel_importance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute channel importance for a given input.
        
        Args:
            x: Input tensor (batch, channels, time)
        
        Returns:
            Channel importance scores
        """
        self.eval()
        with torch.no_grad():
            _ = self.forward(x)
            
            if self.last_spatial_weights is not None:
                # Average over batch
                return self.last_spatial_weights.mean(dim=0)
            else:
                # Fallback: use gradient-based importance
                x.requires_grad = True
                output = self.forward(x)
                output[0, output.argmax()].backward()
                if x.grad is not None:
                    return x.grad[0].abs().mean(dim=1)
                else:
                    return torch.zeros(self.n_channels)
    
    def get_temporal_importance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal importance for a given input.
        
        Args:
            x: Input tensor (batch, channels, time)
        
        Returns:
            Temporal importance scores
        """
        self.eval()
        with torch.no_grad():
            _ = self.forward(x)
            
            if self.last_temporal_weights is not None:
                # Average over batch and channels
                return self.last_temporal_weights[0].mean(dim=0)
            else:
                # Fallback: use gradient-based importance
                x.requires_grad = True
                output = self.forward(x)
                output[0, output.argmax()].backward()
                if x.grad is not None:
                    return x.grad[0].abs().mean(dim=0)
                else:
                    return torch.zeros(self.n_samples)


class SelfExplainingEEGModel(InterpretableEEGModel):
    """
    Enhanced interpretable model with concept-based explanations.
    
    This model learns concept activations that correspond to
    meaningful EEG patterns (e.g., alpha rhythm, beta rhythm),
    making explanations more intuitive for clinicians.
    
    Args:
        n_concepts: Number of learned concepts
    """
    
    def __init__(self, *args, n_concepts: int = 8, **kwargs):
        super(SelfExplainingEEGModel, self).__init__(*args, **kwargs)
        
        self.n_concepts = n_concepts
        
        # Get flattened size by doing a forward pass
        flattened_size = None
        with torch.no_grad():
            dummy = torch.zeros(1, self.n_channels, self.n_samples)
            dummy = self.temporal_conv(dummy)
            if self.use_spatial_attention and self.spatial_attention is not None:
                dummy, _ = self.spatial_attention(dummy)
            dummy = self.feature_conv(dummy)
            if self.use_temporal_attention and self.temporal_attention is not None:
                dummy, _ = self.temporal_attention(dummy)
            dummy = self.features(dummy)
            flattened_size = dummy.view(1, -1).shape[1]
        
        # Concept bottleneck layer
        concept_dim = 64
        self.concept_bottleneck = nn.Sequential(
            nn.Linear(flattened_size, concept_dim),
            nn.ReLU(),
            nn.Linear(concept_dim, n_concepts),
            nn.Sigmoid()  # Concept activations between 0 and 1
        )
        
        # Concept classifier (interpretable linear model)
        self.concept_classifier = nn.Linear(n_concepts, self.n_classes)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both logits and concept activations.
        
        Returns:
            logits: Classification logits
            concepts: Concept activation values
        """
        # Feature extraction (same as parent)
        x = self.temporal_conv(x)
        
        if self.use_spatial_attention and self.spatial_attention is not None:
            x, _ = self.spatial_attention(x)
        
        x = self.feature_conv(x)
        
        if self.use_temporal_attention and self.temporal_attention is not None:
            x, _ = self.temporal_attention(x)
        
        x = self.features(x)
        x = x.view(x.size(0), -1)
        
        # Concept bottleneck
        concepts = self.concept_bottleneck(x)
        
        # Classification using concepts
        logits = self.concept_classifier(concepts)
        
        return logits, concepts
    
    def explain_with_concepts(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Explain prediction using concept activations.
        
        Returns:
            Dictionary with concept names and importance scores
        """
        logits, concepts = self.forward(x)
        pred_class = logits.argmax(dim=1)
        
        # Get concept weights for predicted class
        concept_weights = self.concept_classifier.weight[pred_class]
        
        # Top concepts
        top_k = 5
        top_concepts = torch.topk(concept_weights, top_k)
        
        concept_names = [f"Concept_{i}" for i in range(self.n_concepts)]
        
        return {
            'concept_activations': concepts[0],
            'concept_weights': concept_weights,
            'top_concepts': [(concept_names[i], float(concept_weights[i].item())) 
                           for i in top_concepts.indices[0]],
            'predicted_class': pred_class.item()
        }