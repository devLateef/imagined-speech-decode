"""
Evaluation metrics for EEG-BCI Assistive package
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    cohen_kappa_score
)


class MetricsTracker:
    """
    Track and compute metrics during training and evaluation.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.labels = []
        self.losses = []
    
    def update(self, predictions: np.ndarray, labels: np.ndarray, loss: Optional[float] = None):
        """Update metrics with new batch"""
        self.predictions.extend(predictions)
        self.labels.extend(labels)
        if loss is not None:
            self.losses.append(loss)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Returns:
            Dictionary with accuracy, precision, recall, f1, kappa
        """
        predictions = np.array(self.predictions)
        labels = np.array(self.labels)
        
        # Accuracy
        accuracy = accuracy_score(labels, predictions)
        
        # Precision, recall, f1
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted', zero_division=0
        )
        
        # Cohen's Kappa
        kappa = cohen_kappa_score(labels, predictions)
        
        # Average loss
        avg_loss = np.mean(self.losses) if self.losses else 0.0
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'kappa': float(kappa),
            'loss': float(avg_loss)
        }
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        return confusion_matrix(self.labels, self.predictions)
    
    def get_classification_report(self, target_names: Optional[List[str]] = None) -> str:
        """Get detailed classification report"""
        report = classification_report(
            self.labels, 
            self.predictions,
            target_names=target_names,
            zero_division=0
        )
        return report if isinstance(report, str) else str(report)


def compute_metrics(y_true: np.ndarray, 
                    y_pred: np.ndarray,
                    average: str = 'weighted') -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        average: Averaging method for multiclass
    
    Returns:
        Dictionary with metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0  # type: ignore
    )
    kappa = cohen_kappa_score(y_true, y_pred)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'kappa': float(kappa)
    }


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[int, float]:
    """
    Compute per-class accuracy.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Dictionary mapping class ID to accuracy
    """
    unique_classes = np.unique(y_true)
    per_class = {}
    
    for cls in unique_classes:
        mask = y_true == cls
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == cls).mean()
            per_class[int(cls)] = float(class_acc)
    
    return per_class