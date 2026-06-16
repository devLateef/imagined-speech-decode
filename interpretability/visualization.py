"""
Visualization utilities for model interpretability
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from sklearn.metrics import confusion_matrix


def plot_channel_importance(channel_names: List[str], 
                            importance: np.ndarray,
                            title: str = "Channel Importance",
                            save_path: Optional[str] = None):
    """
    Plot channel importance as a horizontal bar chart.
    
    Args:
        channel_names: List of channel names
        importance: Importance values for each channel
        title: Plot title
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort by importance
    sorted_idx = np.argsort(importance)
    sorted_names = [channel_names[i] for i in sorted_idx]
    sorted_importance = importance[sorted_idx]
    
    # Create bar chart
    colors = plt.cm.get_cmap('viridis')(np.linspace(0.2, 0.8, len(sorted_names)))
    bars = ax.barh(sorted_names, sorted_importance, color=colors)
    
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for bar, val in zip(bars, sorted_importance):
        ax.text(val + 0.01 * max(importance), bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_temporal_attention(attention: np.ndarray,
                            sampling_rate: int = 128,
                            peaks: Optional[List[int]] = None,
                            title: str = "Temporal Attention Map",
                            save_path: Optional[str] = None):
    """
    Plot temporal attention over time.
    
    Args:
        attention: Attention values over time
        sampling_rate: Sampling rate in Hz
        peaks: Optional peak indices to mark
        title: Plot title
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    time_axis = np.arange(len(attention)) / sampling_rate
    
    ax.plot(time_axis, attention, 'b-', linewidth=1.5, label='Attention')
    ax.fill_between(time_axis, attention, alpha=0.3)
    
    if peaks:
        for peak in peaks:
            ax.axvline(peak / sampling_rate, color='r', linestyle='--', 
                      alpha=0.7, linewidth=1)
    
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Attention Weight', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          class_names: List[str],
                          title: str = "Confusion Matrix",
                          save_path: Optional[str] = None):
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, square=True)
    
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(title, fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_training_history(history: Dict[str, List[float]],
                          save_path: Optional[str] = None):
    """
    Plot training history including loss and accuracy curves.
    
    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save the figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_topographic_map(channel_names: List[str],
                         values: np.ndarray,
                         positions: Dict[str, Tuple[float, float]],
                         title: str = "Topographic Map",
                         save_path: Optional[str] = None):
    """
    Plot topographic map of channel values.
    
    Args:
        channel_names: List of channel names
        values: Values for each channel
        positions: Dictionary mapping channel names to (x, y) positions
        title: Plot title
        save_path: Path to save the figure
    """
    from scipy.interpolate import RBFInterpolator
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Get positions and values
    pos_list = [positions.get(ch, (0, 0)) for ch in channel_names]
    pos_array = np.array(pos_list)
    
    # Create grid for interpolation
    grid_x = np.linspace(-1.2, 1.2, 50)
    grid_y = np.linspace(-1.0, 1.0, 50)
    grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)
    
    # Interpolate
    interpolator = RBFInterpolator(pos_array, values, kernel='thin_plate_spline')
    grid_points = np.stack([grid_xx.ravel(), grid_yy.ravel()], axis=1)
    grid_values = interpolator(grid_points).reshape(grid_xx.shape)
    
    # Plot contour
    contour = ax.contourf(grid_xx, grid_yy, grid_values, levels=20, cmap='RdBu_r')
    plt.colorbar(contour, ax=ax, label='Value')
    
    # Plot channel positions
    normalized_values = (values - values.min()) / (values.max() - values.min() + 1e-8)
    
    for ch, pos, val in zip(channel_names, pos_array, normalized_values):
        size = 50 + 200 * val
        ax.scatter(pos[0], pos[1], s=size, c='black', alpha=0.7, zorder=5)
        ax.annotate(ch, (pos[0], pos[1]), xytext=(5, 5),
                   textcoords='offset points', fontsize=8)
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.1, 0.9)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Left-Right', fontsize=12)
    ax.set_ylabel('Front-Back', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig