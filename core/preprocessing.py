"""
EEG Preprocessing pipeline with advanced filtering and artifact removal
"""

import numpy as np
from scipy import signal
from scipy.stats import zscore
from typing import Tuple, Optional, List
from sklearn.decomposition import FastICA
import warnings
warnings.filterwarnings('ignore')


class EEGPreprocessor:
    """
    Comprehensive EEG preprocessing pipeline
    
    Steps:
    1. Bandpass filtering (0.5-40 Hz)
    2. Notch filtering (50/60 Hz power line)
    3. ICA for artifact removal (eye blinks, muscle)
    4. Z-score normalization
    5. Channel interpolation (optional)
    """
    
    def __init__(self, 
                 sampling_rate: int = 128,
                 bandpass_low: float = 0.5,
                 bandpass_high: float = 40.0,
                 notch_freq: float = 60.0,
                 use_ica: bool = False,
                 n_ica_components: int = 10):
        """
        Initialize preprocessor
        
        Args:
            sampling_rate: EEG sampling rate in Hz
            bandpass_low: Low cutoff frequency
            bandpass_high: High cutoff frequency
            notch_freq: Power line frequency (50 or 60 Hz)
            use_ica: Whether to apply ICA for artifact removal
            n_ica_components: Number of ICA components
        """
        self.sampling_rate = sampling_rate
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.notch_freq = notch_freq
        self.use_ica = use_ica
        self.n_ica_components = n_ica_components
        
        # Precompute filters
        self._init_filters()
        
        # ICA model (fitted on data)
        self.ica = None
        
    def _init_filters(self):
        """Initialize Butterworth filters"""
        nyquist = self.sampling_rate / 2
        
        # Bandpass filter
        self.bandpass_sos = signal.butter(
            4, 
            [self.bandpass_low / nyquist, self.bandpass_high / nyquist],
            btype='band', 
            output='sos'
        )
        
        # Notch filter
        if self.notch_freq < nyquist:
            self.notch_b, self.notch_a = signal.iirnotch(
                self.notch_freq / nyquist, 
                30
            )
        else:
            self.notch_b, self.notch_a = None, None
    
    def apply_bandpass(self, data: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to remove DC drift and high-frequency noise
        """
        if data.ndim == 2:
            n_channels, n_samples = data.shape
            filtered = np.zeros_like(data)
            for ch in range(n_channels):
                filtered[ch] = signal.sosfilt(self.bandpass_sos, data[ch])
            return filtered
        else:
            return np.asarray(signal.sosfilt(self.bandpass_sos, data))
    
    def apply_notch(self, data: np.ndarray) -> np.ndarray:
        """
        Apply notch filter to remove power line interference
        """
        if self.notch_b is None:
            return data
        
        if data.ndim == 2:
            n_channels, n_samples = data.shape
            filtered = np.zeros_like(data)
            for ch in range(n_channels):
                filtered[ch] = signal.filtfilt(self.notch_b, self.notch_a, data[ch])
            return filtered
        else:
            return signal.filtfilt(self.notch_b, self.notch_a, data)
    
    def apply_ica_filter(self, data: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
        """
        Apply ICA to remove eye blink and muscle artifacts
        
        Assumes eye blink components have high amplitude and low frequency
        """
        n_components = n_components or min(self.n_ica_components, data.shape[0])
        
        # Reshape for ICA: (channels, time) -> (time, channels)
        data_t = data.T
        
        # Fit ICA
        self.ica = FastICA(n_components=n_components, random_state=42)
        components = self.ica.fit_transform(data_t)
        
        # Identify artifact components (simplified heuristic)
        # Look for components with high kurtosis (eye blinks) or high frequency (muscle)
        component_features = []
        for i in range(components.shape[1]):
            comp = components[:, i]
            feature = {
                'kurtosis': np.mean((comp - comp.mean())**4) / (comp.std()**4 + 1e-8),
                'peak_to_peak': comp.max() - comp.min(),
                'zero_crossings': np.sum(np.diff(np.signbit(comp))),
                'variance': comp.var()
            }
            component_features.append(feature)
        
        # Mark components with high kurtosis as artifacts (eye blinks)
        kurtosis_vals = [f['kurtosis'] for f in component_features]
        threshold = np.percentile(kurtosis_vals, 75)
        artifact_indices = [i for i, k in enumerate(kurtosis_vals) if k > threshold]
        
        # Remove artifact components
        if artifact_indices:
            components[:, artifact_indices] = 0
        
        # Reconstruct
        reconstructed = self.ica.inverse_transform(components)
        
        return reconstructed.T
    
    def normalize(self, data: np.ndarray, method: str = 'zscore') -> np.ndarray:
        """
        Normalize EEG data
        
        Args:
            method: 'zscore', 'minmax', or 'standard'
        """
        if method == 'zscore':
            if data.ndim == 2:
                for ch in range(data.shape[0]):
                    data[ch] = np.asarray(zscore(data[ch]))
            else:
                data = np.asarray(zscore(data))
        elif method == 'minmax':
            data = (data - data.min()) / (data.max() - data.min() + 1e-8)
        elif method == 'standard':
            data = (data - data.mean()) / (data.std() + 1e-8)
        
        return data
    
    def preprocess(self, 
                   data: np.ndarray,
                   apply_bandpass: bool = True,
                   apply_notch: bool = True,
                   apply_normalization: bool = True,
                   normalization_method: str = 'zscore') -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Args:
            data: EEG data shape (channels, time) or (samples, channels, time)
            apply_bandpass: Apply bandpass filter
            apply_notch: Apply notch filter
            apply_normalization: Apply normalization
            normalization_method: Normalization method
            
        Returns:
            Preprocessed EEG data
        """
        # Handle batch dimension
        original_shape = data.shape
        if data.ndim == 3:
            n_samples, n_channels, n_time = data.shape
            processed = np.zeros_like(data)
            for i in range(n_samples):
                processed[i] = self._preprocess_single(
                    data[i], apply_bandpass, apply_notch, 
                    apply_normalization, normalization_method
                )
            return processed
        else:
            return self._preprocess_single(
                data, apply_bandpass, apply_notch,
                apply_normalization, normalization_method
            )
    
    def _preprocess_single(self, 
                          data: np.ndarray,
                          apply_bandpass: bool,
                          apply_notch: bool,
                          apply_normalization: bool,
                          normalization_method: str) -> np.ndarray:
        """Preprocess single trial"""
        
        if apply_bandpass:
            data = self.apply_bandpass(data)
        
        if apply_notch:
            data = self.apply_notch(data)
        
        if self.use_ica:
            data = self.apply_ica_filter(data)
        
        if apply_normalization:
            data = self.normalize(data, method=normalization_method)
        
        return data
    
    def extract_frequency_bands(self, data: np.ndarray) -> dict:
        """
        Extract power in different frequency bands
        
        Returns dictionary with band powers
        """
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 40)
        }
        
        result = {}
        nyquist = self.sampling_rate / 2
        
        for band_name, (low, high) in bands.items():
            sos = signal.butter(4, [low/nyquist, high/nyquist], btype='band', output='sos')
            
            if data.ndim == 2:
                band_power = 0
                for ch in range(data.shape[0]):
                    filtered = np.asarray(signal.sosfilt(sos, data[ch]))
                    band_power += np.mean(filtered ** 2)
                result[band_name] = band_power / data.shape[0]
            else:
                filtered = np.asarray(signal.sosfilt(sos, data))
                result[band_name] = np.mean(filtered ** 2)
        
        return result