"""
EEG Preprocessing pipeline - FIXED for EEGIS dataset
"""

import numpy as np
from scipy import signal
from scipy.stats import zscore
from typing import Optional, List
import warnings
warnings.filterwarnings('ignore')


class EEGPreprocessorFixed:
    """
    Fixed EEG preprocessing - applies filtering OR normalization, not both.
    
    For EEGIS dataset:
    - The dataset already provides filtered bands (alpha, beta, etc.)
    - Only apply normalization, skip filtering
    """
    
    def __init__(self, 
                 sampling_rate: int = 128,
                 use_bandpass: bool = False,  # DISABLED by default
                 use_notch: bool = False,     # DISABLED by default
                 use_ica: bool = False,
                 n_ica_components: int = 10):
        """
        Initialize preprocessor
        
        Args:
            sampling_rate: EEG sampling rate in Hz
            use_bandpass: Enable bandpass (default: False - dataset already filtered)
            use_notch: Enable notch (default: False - dataset already filtered)
            use_ica: Whether to apply ICA for artifact removal
            n_ica_components: Number of ICA components
        """
        self.sampling_rate = sampling_rate
        self.use_bandpass = use_bandpass
        self.use_notch = use_notch
        self.use_ica = use_ica
        self.n_ica_components = n_ica_components
        
        # Precompute filters (only if needed)
        self._init_filters()
        
        # ICA model
        self.ica = None
        
    def _init_filters(self):
        """Initialize Butterworth filters (only if enabled)"""
        nyquist = self.sampling_rate / 2
        
        if self.use_bandpass:
            self.bandpass_sos = signal.butter(
                4, 
                [0.5 / nyquist, 40.0 / nyquist],
                btype='band', 
                output='sos'
            )
        
        if self.use_notch:
            self.notch_b, self.notch_a = signal.iirnotch(
                60.0 / nyquist, 30
            )
    
    def apply_bandpass(self, data: np.ndarray) -> np.ndarray:
        """Apply bandpass filter only if enabled"""
        if not self.use_bandpass:
            return data
        
        if data.ndim == 2:
            n_channels = data.shape[0]
            filtered = np.zeros_like(data)
            for ch in range(n_channels):
                filtered[ch] = signal.sosfilt(self.bandpass_sos, data[ch])
            return filtered
        else:
            return np.asarray(signal.sosfilt(self.bandpass_sos, data))
    
    def apply_notch(self, data: np.ndarray) -> np.ndarray:
        """Apply notch filter only if enabled"""
        if not self.use_notch:
            return data
        
        if data.ndim == 2:
            n_channels = data.shape[0]
            filtered = np.zeros_like(data)
            for ch in range(n_channels):
                filtered[ch] = signal.filtfilt(self.notch_b, self.notch_a, data[ch])
            return filtered
        else:
            return signal.filtfilt(self.notch_b, self.notch_a, data)
    
    def normalize_channel_wise(self, data: np.ndarray) -> np.ndarray:
        """
        Per-channel z-score normalization.
        This is the ONLY normalization you need for EEGIS.
        
        Preserves: Spatial patterns between channels
        Maintains: Relative differences between samples
        """
        if data.ndim == 2:
            n_channels = data.shape[0]
            normalized = np.zeros_like(data)
            for ch in range(n_channels):
                std = data[ch].std()
                mean = data[ch].mean()
                if std > 1e-8:
                    normalized[ch] = (data[ch] - mean) / std
                else:
                    normalized[ch] = data[ch]
            return normalized
        else:
            # Handle 3D: (samples, channels, time)
            n_samples, n_channels, n_time = data.shape
            normalized = np.zeros_like(data)
            for i in range(n_samples):
                for ch in range(n_channels):
                    std = data[i, ch, :].std()
                    mean = data[i, ch, :].mean()
                    if std > 1e-8:
                        normalized[i, ch, :] = (data[i, ch, :] - mean) / std
                    else:
                        normalized[i, ch, :] = data[i, ch, :]
            return normalized
    
    def normalize_global(self, data: np.ndarray) -> np.ndarray:
        """
        Global normalization (mean=0, std=1 across all data).
        
        WARNING: Only use this if you're NOT using channel-wise normalization.
        Using both will cause the 0.017 ratio issue.
        """
        mean = data.mean()
        std = data.std()
        if std > 1e-8:
            return (data - mean) / std
        return data
    
    def apply_ica_filter(self, data: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
        """
        Apply ICA to remove eye blink and muscle artifacts
        """
        if not self.use_ica:
            return data
        
        from sklearn.decomposition import FastICA
        
        n_components = n_components or min(self.n_ica_components, data.shape[0])
        
        # Reshape for ICA
        data_t = data.T
        self.ica = FastICA(n_components=n_components, random_state=42)
        components = self.ica.fit_transform(data_t)
        
        # Identify artifact components (high kurtosis = eye blinks)
        kurtosis_vals = []
        for i in range(components.shape[1]):
            comp = components[:, i]
            kurt = np.mean((comp - comp.mean())**4) / (comp.std()**4 + 1e-8)
            kurtosis_vals.append(kurt)
        
        threshold = np.percentile(kurtosis_vals, 75)
        artifact_indices = [i for i, k in enumerate(kurtosis_vals) if k > threshold]
        
        if artifact_indices:
            components[:, artifact_indices] = 0
        
        reconstructed = self.ica.inverse_transform(components)
        return reconstructed.T
    
    def preprocess(self, 
                   data: np.ndarray,
                   normalize: bool = True,
                   normalization_type: str = 'channel_wise',
                   apply_filters: bool = False) -> np.ndarray:
        """
        Main preprocessing pipeline
        
        Args:
            data: EEG data (channels, time) or (samples, channels, time)
            normalize: Apply normalization
            normalization_type: 'channel_wise' or 'global'
            apply_filters: Apply bandpass/notch filters (default: False)
        
        Returns:
            Preprocessed EEG data
        """
        # Handle 3D batch
        if data.ndim == 3:
            n_samples, n_channels, n_time = data.shape
            processed = np.zeros_like(data)
            for i in range(n_samples):
                processed[i] = self.preprocess_single(
                    data[i], normalize, normalization_type, apply_filters
                )
            return processed
        else:
            return self.preprocess_single(
                data, normalize, normalization_type, apply_filters
            )
    
    def preprocess_single(self, 
                         data: np.ndarray,
                         normalize: bool = True,
                         normalization_type: str = 'channel_wise',
                         apply_filters: bool = False) -> np.ndarray:
        """
        Preprocess single trial
        """
        # Only apply filters if explicitly requested
        # For EEGIS, apply_filters should be False
        if apply_filters:
            data = self.apply_bandpass(data)
            data = self.apply_notch(data)
        
        # ICA (optional)
        if self.use_ica:
            data = self.apply_ica_filter(data)
        
        # Normalization
        if normalize:
            if normalization_type == 'channel_wise':
                data = self.normalize_channel_wise(data)
            elif normalization_type == 'global':
                data = self.normalize_global(data)
        
        return data
    
    def preprocess_for_eegis(self, data: np.ndarray) -> np.ndarray:
        """
        Optimal preprocessing for EEGIS dataset.
        
        Only applies channel-wise normalization.
        NO FILTERING (dataset is already filtered).
        """
        return self.preprocess(
            data,
            normalize=True,
            normalization_type='channel_wise',
            apply_filters=False  # CRITICAL: Skip filtering
        )
    
    def extract_frequency_bands(self, data: np.ndarray) -> dict:
        """Extract power in different frequency bands"""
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