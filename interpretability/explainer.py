"""
Model interpretability using SHAP, LIME, and Integrated Gradients
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
from captum.attr import IntegratedGradients, DeepLift, Saliency
import shap
from lime.lime_tabular import LimeTabularExplainer
import warnings
warnings.filterwarnings('ignore')


class EEGModelExplainer:
    """
    Comprehensive interpretability suite for EEG models
    
    Methods:
    - SHAP: Feature importance across time and channels
    - Integrated Gradients: Deep learning attribution
    - LIME: Local model-agnostic explanations
    - Temporal Attention: Time-based importance maps
    """
    
    def __init__(self,
                 model: torch.nn.Module,
                 n_channels: int = 14,
                 n_samples: int = 128,
                 channel_names: Optional[List[str]] = None,
                 sampling_rate: int = 128):
        """
        Initialize explainer
        
        Args:
            model: Trained PyTorch model
            n_channels: Number of EEG channels
            n_samples: Number of time samples
            channel_names: Names of EEG channels
            sampling_rate: Sampling rate in Hz
        """
        self.model = model
        self.model.eval()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.sampling_rate = sampling_rate
        
        # Channel names
        self.channel_names = channel_names or [f"ch_{i}" for i in range(n_channels)]
        
        # Initialize attribution methods
        self.integrated_gradients = IntegratedGradients(model)
        self.saliency = Saliency(model)
        self.deep_lift = DeepLift(model)
        
        # Store explanations
        self.last_explanation = None
    
    def explain_with_shap(self,
                         eeg_sample: np.ndarray,
                         background_data: np.ndarray,
                         class_idx: Optional[int] = None) -> Dict[str, Any]:
        """
        SHAP explanation
        
        Args:
            eeg_sample: Single EEG trial (channels, time)
            background_data: Background data for SHAP (100-200 samples)
            class_idx: Target class (None = predicted class)
            
        Returns:
            Dictionary with SHAP values and importance scores
        """
        print("📊 Computing SHAP explanations...")
        
        # Convert to tensor
        eeg_tensor = eeg_sample
        if isinstance(eeg_sample, np.ndarray):
            eeg_tensor = torch.FloatTensor(eeg_sample).unsqueeze(0)
        
        # Get predicted class if not specified
        if class_idx is None:
            with torch.no_grad():
                logits = self.model(eeg_tensor)
                class_idx = logits.argmax(dim=1).item()
        
        # Prepare background
        if background_data.shape[0] > 100:
            background_data = background_data[:100]
        
        # Create SHAP explainer
        background_tensor = torch.FloatTensor(background_data)
        explainer = shap.DeepExplainer(self.model, background_tensor)
        
        # Get SHAP values
        shap_values = explainer.shap_values(eeg_tensor)
        
        # Extract for target class
        if isinstance(shap_values, list) and class_idx is not None:
            shap_values = shap_values[class_idx]
        
        # Convert to numpy if needed
        if isinstance(shap_values, torch.Tensor):
            shap_values = shap_values.detach().cpu().numpy()
        elif isinstance(shap_values, list):
            shap_values = np.array([s.detach().cpu().numpy() if isinstance(s, torch.Tensor) else s for s in shap_values])
        
        # Aggregate over time dimension
        channel_importance = np.abs(shap_values[0]).mean(axis=1)
        time_importance = np.abs(shap_values[0]).mean(axis=0)
        
        # Top channels
        top_channels_idx = np.argsort(channel_importance)[-5:][::-1]
        top_channels = [self.channel_names[i] for i in top_channels_idx]
        
        result = {
            'shap_values': shap_values[0],
            'channel_importance': channel_importance,
            'time_importance': time_importance,
            'top_channels': top_channels,
            'top_channels_idx': top_channels_idx,
            'predicted_class': class_idx
        }
        
        print(f"   ✓ Most important channels: {top_channels}")
        self.last_explanation = result
        
        return result
    
    def explain_with_integrated_gradients(self,
                                          eeg_sample: np.ndarray,
                                          class_idx: Optional[int] = None,
                                          n_steps: int = 50) -> Dict[str, Any]:
        """
        Integrated Gradients attribution
        
        Based on Sundararajan et al. 2017
        """
        print("📊 Computing Integrated Gradients...")
        
        # Convert to tensor if needed
        eeg_tensor = eeg_sample
        if isinstance(eeg_sample, np.ndarray):
            eeg_tensor = torch.FloatTensor(eeg_sample).unsqueeze(0)
        
        # Get target class
        if class_idx is None:
            with torch.no_grad():
                logits = self.model(eeg_tensor)
                class_idx = logits.argmax(dim=1).item()
        
        # Compute attributions
        attributions = self.integrated_gradients.attribute(
            eeg_tensor,
            target=class_idx,
            n_steps=n_steps
        )
        
        # Convert to numpy
        if isinstance(attributions, torch.Tensor):
            attributions_np = attributions.detach().cpu().numpy()
        else:
            attributions_np = np.asarray(attributions)
        
        # Aggregate by channel and time
        channel_attribution = np.abs(attributions_np[0]).mean(axis=1)
        time_attribution = np.abs(attributions_np[0]).mean(axis=0)
        
        # Find peak time
        peak_time = np.argmax(time_attribution)
        peak_time_ms = (peak_time / self.sampling_rate) * 1000
        
        result = {
            'attributions': attributions_np[0],
            'channel_importance': channel_attribution,
            'time_importance': time_attribution,
            'peak_time_ms': peak_time_ms,
            'peak_time_sample': peak_time,
            'predicted_class': class_idx
        }
        
        print(f"   ✓ Peak neural activity at {peak_time_ms:.1f} ms")
        
        return result
    
    def explain_with_lime(self,
                         eeg_sample: np.ndarray,
                         class_idx: Optional[int] = None,
                         num_features: int = 20) -> Dict[str, Any]:
        """
        LIME explanation
        
        Args:
            eeg_sample: Single EEG trial (channels, time)
            class_idx: Target class
            num_features: Number of features to show
        """
        print("📊 Computing LIME explanations...")
        
        # Flatten sample
        flat_sample = eeg_sample.flatten()
        n_features = len(flat_sample)
        
        # Define prediction function
        def predict_fn(x):
            batch_size = x.shape[0]
            x_reshaped = x.reshape(batch_size, self.n_channels, self.n_samples)
            x_tensor = torch.FloatTensor(x_reshaped)
            with torch.no_grad():
                logits = self.model(x_tensor)
                return F.softmax(logits, dim=1).numpy()
        
        # Feature names
        feature_names = [f"{self.channel_names[i // self.n_samples]}_t{i % self.n_samples}"
                        for i in range(n_features)]
        
        # Create explainer
        explainer = LimeTabularExplainer(
            np.random.randn(100, n_features),
            feature_names=feature_names,
            mode='classification'
        )
        
        # Get explanation
        exp = explainer.explain_instance(
            flat_sample,
            predict_fn,
            num_features=num_features,
            labels=[class_idx] if class_idx is not None else None
        )
        
        # Extract important features
        important_features = exp.as_list(label=class_idx) if class_idx is not None else exp.as_list()
        
        result = {
            'lime_explanation': exp,
            'important_features': important_features[:10],
            'feature_importance_dict': dict(important_features)
        }
        
        print(f"   ✓ Top feature: {important_features[0][0] if important_features else 'None'}")
        
        return result
    
    def compute_temporal_attention(self, eeg_sample: np.ndarray) -> Dict[str, Any]:
        """
        Compute temporal attention from model
        
        Requires model with attention mechanism
        """
        print("📊 Computing temporal attention...")
        
        # Convert to tensor if needed
        eeg_tensor = eeg_sample
        if isinstance(eeg_sample, np.ndarray):
            eeg_tensor = torch.FloatTensor(eeg_sample).unsqueeze(0)
        
        # Try to get attention weights if model supports it
        attention_method = getattr(self.model, 'get_attention_weights', None)
        if attention_method is not None and callable(attention_method):
            try:
                attention_weights = attention_method(eeg_tensor)
                if isinstance(attention_weights, torch.Tensor):
                    attention_map = attention_weights[0].detach().cpu().numpy()
                else:
                    # Convert to array and extract first element
                    weights_array = np.asarray(attention_weights)
                    if weights_array.ndim > 1:
                        attention_map = weights_array[0]
                    else:
                        attention_map = weights_array
            except Exception:
                # Fall back to gradient-based attention
                eeg_tensor.requires_grad = True
                logits = self.model(eeg_tensor)
                pred_class = logits.argmax(dim=1).item()
                self.model.zero_grad()
                logits[0, pred_class].backward()
                if eeg_tensor.grad is not None:
                    attention_map = eeg_tensor.grad[0].abs().mean(dim=0).detach().cpu().numpy()
                else:
                    attention_map = np.zeros((self.n_samples,))
        else:
            # Use gradient-based attention
            eeg_tensor.requires_grad = True
            
            # Forward pass
            logits = self.model(eeg_tensor)
            pred_class = logits.argmax(dim=1).item()
            
            # Backward pass
            self.model.zero_grad()
            logits[0, pred_class].backward()
            
            # Get gradients as attention
            if eeg_tensor.grad is not None:
                attention_map = eeg_tensor.grad[0].abs().mean(dim=0).detach().cpu().numpy()
            else:
                attention_map = np.zeros((self.n_samples,))
        
        # Smooth attention map
        from scipy.ndimage import gaussian_filter1d
        smoothed_attention = gaussian_filter1d(attention_map, sigma=3)
        
        # Find peaks
        from scipy.signal import find_peaks
        normalized = smoothed_attention / (smoothed_attention.max() + 1e-8)
        peaks, _ = find_peaks(normalized, height=0.6, distance=20)
        
        result = {
            'attention_map': attention_map,
            'smoothed_attention': smoothed_attention,
            'attention_peaks': peaks.tolist(),
            'peak_times_ms': [(p / self.sampling_rate) * 1000 for p in peaks]
        }
        
        print(f"   ✓ Attention peaks at: {[f'{t:.0f}ms' for t in result['peak_times_ms']]}")
        
        return result
    
    def generate_full_report(self,
                            eeg_sample: np.ndarray,
                            background_data: np.ndarray,
                            save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive explanation report
        """
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE EXPLANATION REPORT")
        print("="*60)
        
        # Run all explanation methods
        shap_result = self.explain_with_shap(eeg_sample, background_data)
        ig_result = self.explain_with_integrated_gradients(eeg_sample)
        attention_result = self.compute_temporal_attention(eeg_sample)
        
        # Combine results
        report = {
            'shap': shap_result,
            'integrated_gradients': ig_result,
            'temporal_attention': attention_result,
            'summary': {
                'top_channels': shap_result['top_channels'],
                'peak_attention_ms': attention_result['peak_times_ms'],
                'peak_neural_activity_ms': ig_result['peak_time_ms']
            }
        }
        
        print("\n📊 EXPLANATION SUMMARY")
        print("-"*40)
        print(f"Most important channels: {', '.join(shap_result['top_channels'])}")
        print(f"Peak neural activity: {ig_result['peak_time_ms']:.1f} ms")
        print(f"Attention peaks at: {[f'{t:.0f}ms' for t in attention_result['peak_times_ms']]}")
        
        # Create visualization
        fig = self._create_report_figure(shap_result, ig_result, attention_result)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n✅ Report saved to {save_path}")
        
        plt.show()
        
        return report
    
    def _create_report_figure(self, shap_result, ig_result, attention_result):
        """Create visualization figure for report"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Channel importance
        ax1 = axes[0, 0]
        channels = self.channel_names[:10]  # Show top 10
        importance = shap_result['channel_importance'][:10]
        ax1.barh(channels, importance)
        ax1.set_xlabel('SHAP Importance')
        ax1.set_title('Channel Importance')
        
        # 2. Temporal attention
        ax2 = axes[0, 1]
        time_axis = np.arange(len(attention_result['smoothed_attention'])) / self.sampling_rate
        ax2.plot(time_axis, attention_result['smoothed_attention'], 'b-', linewidth=1.5)
        for peak in attention_result['attention_peaks']:
            ax2.axvline(peak / self.sampling_rate, color='r', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Attention Weight')
        ax2.set_title('Temporal Attention Map')
        
        # 3. Integrated Gradients heatmap
        ax3 = axes[1, 0]
        im = ax3.imshow(ig_result['attributions'], aspect='auto', cmap='RdBu_r')
        ax3.set_xlabel('Time (samples)')
        ax3.set_ylabel('Channel')
        ax3.set_title('Integrated Gradients')
        plt.colorbar(im, ax=ax3)
        
        # 4. Time importance
        ax4 = axes[1, 1]
        ax4.plot(ig_result['time_importance'])
        ax4.axvline(ig_result['peak_time_sample'], color='r', linestyle='--', label='Peak')
        ax4.set_xlabel('Time (samples)')
        ax4.set_ylabel('Importance')
        ax4.set_title('Time Importance')
        ax4.legend()
        
        plt.suptitle('Model Explanation Report', fontsize=14)
        plt.tight_layout()
        
        return fig