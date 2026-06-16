"""
Configuration management for EEG-BCI Assistive package
"""

import json
import torch
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Model configuration"""
    n_channels: int = 14
    n_samples: int = 128
    n_classes: int = 9
    dropout_rate: float = 0.3
    cnn_channels: int = 64
    rnn_hidden: int = 128


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration"""
    bandpass_low: float = 0.5
    bandpass_high: float = 40.0
    notch_freq: float = 60.0
    apply_ica: bool = False
    n_ica_components: int = 10
    normalization: str = 'zscore'


@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    validation_split: float = 0.2
    early_stopping_patience: int = 10
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5


@dataclass
class LLMConfig:
    """LLM configuration"""
    model: str = 'gemma3'
    temperature: float = 0.7
    max_tokens: int = 256
    top_p: float = 0.9
    base_url: str = 'http://localhost:11434'


class Config:
    """
    Configuration manager for EEG-BCI Assistive package.
    
    Handles loading/saving configurations and provides defaults.
    """
    
    def __init__(self, config_path: Optional[Path] = None):
        self.model = ModelConfig()
        self.preprocessing = PreprocessingConfig()
        self.training = TrainingConfig()
        self.llm = LLMConfig()
        
        if config_path and Path(config_path).exists():
            self.load(config_path)
    
    def load(self, config_path: Path) -> None:
        """Load configuration from JSON file"""
        with open(config_path, 'r') as f:
            data = json.load(f)
        
        if 'model' in data:
            for key, value in data['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if 'preprocessing' in data:
            for key, value in data['preprocessing'].items():
                if hasattr(self.preprocessing, key):
                    setattr(self.preprocessing, key, value)
        
        if 'training' in data:
            for key, value in data['training'].items():
                if hasattr(self.training, key):
                    setattr(self.training, key, value)
        
        if 'llm' in data:
            for key, value in data['llm'].items():
                if hasattr(self.llm, key):
                    setattr(self.llm, key, value)
    
    def save(self, config_path: Path) -> None:
        """Save configuration to JSON file"""
        data = {
            'model': {
                'n_channels': self.model.n_channels,
                'n_samples': self.model.n_samples,
                'n_classes': self.model.n_classes,
                'dropout_rate': self.model.dropout_rate,
                'cnn_channels': self.model.cnn_channels,
                'rnn_hidden': self.model.rnn_hidden
            },
            'preprocessing': {
                'bandpass_low': self.preprocessing.bandpass_low,
                'bandpass_high': self.preprocessing.bandpass_high,
                'notch_freq': self.preprocessing.notch_freq,
                'apply_ica': self.preprocessing.apply_ica,
                'n_ica_components': self.preprocessing.n_ica_components,
                'normalization': self.preprocessing.normalization
            },
            'training': {
                'epochs': self.training.epochs,
                'batch_size': self.training.batch_size,
                'learning_rate': self.training.learning_rate,
                'weight_decay': self.training.weight_decay,
                'validation_split': self.training.validation_split,
                'early_stopping_patience': self.training.early_stopping_patience,
                'scheduler_patience': self.training.scheduler_patience,
                'scheduler_factor': self.training.scheduler_factor
            },
            'llm': {
                'model': self.llm.model,
                'temperature': self.llm.temperature,
                'max_tokens': self.llm.max_tokens,
                'top_p': self.llm.top_p,
                'base_url': self.llm.base_url
            }
        }
        
        with open(config_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def update(self, **kwargs) -> None:
        """Update configuration with keyword arguments"""
        for key, value in kwargs.items():
            if hasattr(self.model, key):
                setattr(self.model, key, value)
            elif hasattr(self.preprocessing, key):
                setattr(self.preprocessing, key, value)
            elif hasattr(self.training, key):
                setattr(self.training, key, value)
            elif hasattr(self.llm, key):
                setattr(self.llm, key, value)


def get_device() -> torch.device:
    """Get the best available compute device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')