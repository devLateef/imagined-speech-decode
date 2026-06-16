"""
Transfer Learning for Cross-Device EEG Adaptation
Based on EEG-Infinity architecture 
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Union, Optional, Dict, Any
import numpy as np
from tqdm import tqdm


class SpatialDistillationModule(nn.Module):
    """
    Spatial knowledge distillation for cross-headset EEG classification
    
    Transfers spatial patterns from source device to target device
    """
    
    def __init__(self, hidden_dim: int, temperature: float = 3.0):
        super(SpatialDistillationModule, self).__init__()
        
        self.teacher_proj = nn.Linear(hidden_dim, hidden_dim)
        self.student_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temperature = temperature
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Project features to distillation space"""
        return self.student_proj(features)
    
    def distillation_loss(self, 
                         student_features: torch.Tensor,
                         teacher_features: torch.Tensor) -> torch.Tensor:
        """
        Knowledge distillation loss between student and teacher
        
        Args:
            student_features: Features from target device (student)
            teacher_features: Features from source device (teacher)
        """
        student_logits = self.student_proj(student_features)
        teacher_logits = self.teacher_proj(teacher_features)
        
        # Soft targets with temperature scaling
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # KL divergence loss
        distill_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean')
        
        return distill_loss * (self.temperature ** 2)


class DomainAdaptationLoss(nn.Module):
    """
    Domain adaptation loss using CORAL (CORrelation ALignment)
    """
    
    def __init__(self):
        super(DomainAdaptationLoss, self).__init__()
    
    def forward(self, source_features: torch.Tensor, 
                target_features: torch.Tensor) -> torch.Tensor:
        """
        Compute CORAL loss between source and target domains
        
        Args:
            source_features: Features from source domain
            target_features: Features from target domain
        """
        source_cov = self._covariance(source_features)
        target_cov = self._covariance(target_features)
        
        # Frobenius norm of difference
        coral_loss = torch.norm(source_cov - target_cov, p='fro') ** 2
        
        # Normalize by feature dimension
        coral_loss = coral_loss / (source_features.shape[1] ** 2)
        
        return coral_loss
    
    def _covariance(self, features: torch.Tensor) -> torch.Tensor:
        """Compute covariance matrix"""
        features = features - features.mean(dim=0, keepdim=True)
        cov = features.T @ features / (features.size(0) - 1)
        return cov


class CrossDeviceAdapter(nn.Module):
    """
    Cross-device EEG adaptation module
    
    Handles different numbers of channels and sampling rates
    Uses adversarial domain adaptation and knowledge distillation
    """
    
    def __init__(self,
                 source_channels: int,
                 target_channels: int,
                 hidden_dim: int = 64,
                 n_classes: int = 9,
                 dropout_rate: float = 0.3):
        super(CrossDeviceAdapter, self).__init__()
        
        self.source_channels = source_channels
        self.target_channels = target_channels
        
        # Source domain encoder (teacher)
        self.source_encoder = nn.Sequential(
            nn.Linear(source_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Target domain encoder (student)
        self.target_encoder = nn.Sequential(
            nn.Linear(target_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Shared feature space
        self.shared_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, n_classes)
        )
        
        # Domain classifier (adversarial)
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        # Knowledge distillation
        self.distillation = SpatialDistillationModule(hidden_dim)
        
        # Domain adaptation loss
        self.domain_adapt_loss = DomainAdaptationLoss()
        
    def forward(self, 
                x: torch.Tensor, 
                domain: Optional[str] = None,
                return_features: bool = False) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: EEG data (batch, channels, time)
            domain: 'source', 'target', or None (auto-detect)
            return_features: Return intermediate features
            
        Returns:
            predictions: Class logits
            domain_logits: Domain classification logits
        """
        batch_size, n_channels, n_time = x.shape
        
        # Aggregate over time dimension
        spatial_features = x.mean(dim=2)  # (batch, channels)
        
        # Domain-specific encoding
        if domain == 'source' or (domain is None and n_channels == self.source_channels):
            encoded = self.source_encoder(spatial_features)
            domain_label = 0
        else:
            encoded = self.target_encoder(spatial_features)
            domain_label = 1
        
        # Knowledge distillation
        distilled = self.distillation(encoded)
        
        # Classification
        predictions = self.shared_encoder(distilled)
        
        # Domain classification
        domain_logits = self.domain_classifier(encoded)
        
        if return_features:
            return (predictions, domain_logits, encoded)
        
        return (predictions, domain_logits)
    
    def adaptation_loss(self,
                       source_features: torch.Tensor,
                       target_features: torch.Tensor) -> torch.Tensor:
        """
        Compute domain adaptation loss
        """
        return self.domain_adapt_loss(source_features, target_features)
    
    def distillation_loss(self,
                         student_features: torch.Tensor,
                         teacher_features: torch.Tensor) -> torch.Tensor:
        """
        Compute knowledge distillation loss
        """
        return self.distillation.distillation_loss(student_features, teacher_features)


class TransferLearningTrainer:
    """
    Trainer with adversarial domain adaptation for cross-device transfer
    """
    
    def __init__(self, 
                 model: CrossDeviceAdapter,
                 device: torch.device,
                 lambda_adv: float = 0.1,
                 lambda_distill: float = 0.5):
        """
        Args:
            model: CrossDeviceAdapter model
            device: Computation device
            lambda_adv: Adversarial loss weight
            lambda_distill: Distillation loss weight
        """
        self.model = model.to(device)
        self.device = device
        self.lambda_adv = lambda_adv
        self.lambda_distill = lambda_distill
        
    def train_with_adaptation(self,
                             source_loader: DataLoader,
                             target_loader: DataLoader,
                             epochs: int = 50,
                             lr: float = 0.001) -> Dict[str, list]:
        """
        Train model with domain adaptation
        
        Args:
            source_loader: DataLoader for source domain (labeled)
            target_loader: DataLoader for target domain (unlabeled)
            epochs: Number of training epochs
            lr: Learning rate
            
        Returns:
            Training history
        """
        # Optimizers
        classifier_params = (list(self.model.source_encoder.parameters()) +
                            list(self.model.target_encoder.parameters()) +
                            list(self.model.shared_encoder.parameters()))
        
        classifier_optimizer = torch.optim.Adam(classifier_params, lr=lr)
        domain_optimizer = torch.optim.Adam(self.model.domain_classifier.parameters(), lr=lr)
        
        criterion = nn.CrossEntropyLoss()
        
        history = {'classifier_loss': [], 'domain_loss': [], 'adapt_loss': []}
        
        print(f"\n🔄 Training with domain adaptation for {epochs} epochs...")
        
        for epoch in tqdm(range(epochs), desc="Training"):
            # Train on source domain (classification)
            classifier_loss = self._train_classifier(source_loader, classifier_optimizer, criterion)
            
            # Adversarial training with target domain
            domain_loss = self._adversarial_epoch(target_loader, classifier_optimizer, 
                                                  domain_optimizer, criterion)
            
            # Domain adaptation loss
            adapt_loss = self._compute_adaptation_loss(source_loader, target_loader)
            
            history['classifier_loss'].append(classifier_loss)
            history['domain_loss'].append(domain_loss)
            history['adapt_loss'].append(adapt_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Class Loss={classifier_loss:.4f}, "
                      f"Domain Loss={domain_loss:.4f}, Adapt Loss={adapt_loss:.4f}")
        
        return history
    
    def _train_classifier(self, loader, optimizer, criterion) -> float:
        """Train classifier on source domain"""
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass (source domain)
            predictions, _ = self.model(batch_x, domain='source')
            loss = criterion(predictions, batch_y)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)
    
    def _adversarial_epoch(self, loader, class_opt, domain_opt, criterion) -> float:
        """Adversarial training to confuse domain classifier"""
        self.model.train()
        total_loss = 0
        
        for batch_x, _ in loader:
            batch_x = batch_x.to(self.device)
            
            # Forward pass (treat as target domain)
            _, domain_logits = self.model(batch_x, domain='target')
            
            # Want to fool domain classifier (label as source)
            domain_labels = torch.zeros(batch_x.size(0), dtype=torch.long).to(self.device)
            domain_loss = criterion(domain_logits, domain_labels)
            
            # Update both optimizers
            class_opt.zero_grad()
            domain_opt.zero_grad()
            domain_loss.backward()
            class_opt.step()
            domain_opt.step()
            
            total_loss += domain_loss.item()
        
        return total_loss / len(loader)
    
    def _compute_adaptation_loss(self, source_loader, target_loader) -> float:
        """Compute domain adaptation loss"""
        self.model.eval()
        
        source_features = []
        target_features = []
        
        with torch.no_grad():
            for batch_x, _ in source_loader:
                batch_x = batch_x.to(self.device)
                _, _, features = self.model(batch_x, domain='source', return_features=True)
                source_features.append(features)
            
            for batch_x, _ in target_loader:
                batch_x = batch_x.to(self.device)
                _, _, features = self.model(batch_x, domain='target', return_features=True)
                target_features.append(features)
        
        if source_features and target_features:
            source_feat = torch.cat(source_features, dim=0)
            target_feat = torch.cat(target_features, dim=0)
            return self.model.adaptation_loss(source_feat, target_feat).item()
        
        return 0.0