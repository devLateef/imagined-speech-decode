"""
Data augmentation module for EEG-BCI Assistive package.

Provides augmentation techniques specifically designed for EEG data:
- Gaussian noise injection
- Sliding window segmentation
- Channel flipping (spatial augmentation)

Reference: 
Cai et al., 2024 - EEG data augmentation with SNR=30dB Gaussian noise
Ozellas et al., 2024 - Achieved 80.47% accuracy with sliding window augmentation
"""

import numpy as np
from typing import Tuple, List, Optional, Union
import warnings

warnings.filterwarnings('ignore')


class EEGAugmentation:
    """
    Data augmentation for EEG signals.
    
    This class provides multiple augmentation techniques that can be
    applied individually or combined together.
    
    Example:
        >>> augmenter = EEGAugmentation(sampling_rate=128)
        >>> X_aug, y_aug = augmenter.augment_all(X, y, augmentation_factor=3)
    """
    
    def __init__(self, 
                 sampling_rate: int = 128,
                 channel_pairs: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize augmentation module.
        
        Args:
            sampling_rate: EEG sampling rate in Hz (EEGIS uses 128 Hz)
            channel_pairs: Pairs of channels to flip for spatial augmentation
        """
        self.sampling_rate = sampling_rate
        
        # Default channel pairs for EEGIS dataset (Emotiv EPOC+)
        # Left-right symmetrical pairs
        if channel_pairs is None:
            self.channel_pairs = [
                (0, 13),   # AF3 - AF4
                (1, 12),   # F7 - F8
                (2, 11),   # F3 - F4
                (3, 10),   # FC5 - FC6
                (4, 9),    # T7 - T8
                (5, 8),    # P7 - P8
                (6, 7),    # O1 - O2
            ]
        else:
            self.channel_pairs = channel_pairs
    
    # ================================================================
    # 1. GAUSSIAN NOISE INJECTION
    # ================================================================
    
    def add_gaussian_noise(self, 
                           eeg_data: np.ndarray, 
                           snr_db: float = 30.0,
                           noise_std: Optional[float] = None) -> np.ndarray:
        """
        Add Gaussian noise to EEG data.
        
        Args:
            eeg_data: EEG signal of shape (channels, time) or (batch, channels, time)
            snr_db: Signal-to-noise ratio in decibels (typical: 20-40 dB)
            noise_std: Direct noise standard deviation (overrides snr_db)
        
        Returns:
            Noisy EEG signal with same shape as input
        
        Reference:
            Cai et al., 2024 used SNR=5-30dB for EEG augmentation
        """
        # Determine signal power
        signal_power = np.mean(eeg_data ** 2)
        
        # Determine actual noise standard deviation
        actual_noise_std: float
        if noise_std is not None:
            actual_noise_std = noise_std
        else:
            # Calculate noise power from SNR
            # SNR_dB = 10 * log10(signal_power / noise_power)
            noise_power = signal_power / (10 ** (snr_db / 10))
            actual_noise_std = float(np.sqrt(noise_power))
        
        noise = np.random.randn(*eeg_data.shape) * actual_noise_std
        return eeg_data + noise
    
    # ================================================================
    # 2. SLIDING WINDOW SEGMENTATION
    # ================================================================
    
    def sliding_window_augmentation(self,
                                    eeg_data: np.ndarray,
                                    labels: Optional[np.ndarray] = None,
                                    window_size_sec: float = 1.0,
                                    overlap_ratio: float = 0.5) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create overlapping windows from EEG trials.
        
        This is particularly effective for EEGIS dataset since the data is 
        already chunked into 1-second segments. This creates additional
        overlapping windows for augmentation.
        
        Args:
            eeg_data: EEG data of shape (n_trials, channels, time) or (channels, time)
            labels: Labels for each trial (optional)
            window_size_sec: Window size in seconds
            overlap_ratio: Overlap between windows (0-1)
        
        Returns:
            Augmented EEG data and corresponding labels (if provided)
        
        Reference:
            Ozellas et al. achieved 80.47% accuracy with sliding window augmentation
        """
        # Handle single trial input
        single_trial = False
        if eeg_data.ndim == 2:
            eeg_data = eeg_data[np.newaxis, ...]
            single_trial = True
            if labels is not None:
                labels = np.array([labels])
        
        n_trials, n_channels, n_samples = eeg_data.shape
        window_size = int(window_size_sec * self.sampling_rate)
        stride = int(window_size * (1 - overlap_ratio))
        
        # Ensure window size is valid
        if window_size > n_samples:
            raise ValueError(f"Window size ({window_size}) > trial length ({n_samples})")
        
        augmented_windows = []
        augmented_labels = []
        
        for trial_idx in range(n_trials):
            trial_data = eeg_data[trial_idx]
            
            for start in range(0, n_samples - window_size + 1, stride):
                window = trial_data[:, start:start + window_size]
                augmented_windows.append(window)
                
                if labels is not None:
                    augmented_labels.append(labels[trial_idx])
        
        X_aug = np.array(augmented_windows)
        y_aug = np.array(augmented_labels) if labels is not None else None
        
        # Return single trial format if input was single trial
        if single_trial and len(X_aug) == 1:
            X_aug = X_aug[0]
            if y_aug is not None:
                y_aug = y_aug[0]
        
        return X_aug, y_aug
    
    # ================================================================
    # 3. CHANNEL FLIPPING (SPATIAL AUGMENTATION)
    # ================================================================
    
    def flip_channels(self, eeg_data: np.ndarray) -> np.ndarray:
        """
        Flip left-right channel pairs for spatial augmentation.
        
        This exploits the bilateral symmetry of the brain. Flipping left-right
        channel pairs creates a plausible new EEG sample.
        
        Args:
            eeg_data: EEG data of shape (channels, time) or (batch, channels, time)
        
        Returns:
            Channel-flipped EEG data
        """
        eeg_data = eeg_data.copy()
        single_trial = False
        
        if eeg_data.ndim == 2:
            eeg_data = eeg_data[np.newaxis, ...]
            single_trial = True
        
        for left, right in self.channel_pairs:
            # Swap channels
            eeg_data[:, left, :], eeg_data[:, right, :] = \
                eeg_data[:, right, :].copy(), eeg_data[:, left, :].copy()
        
        if single_trial:
            eeg_data = eeg_data[0]
        
        return eeg_data
    
    # ================================================================
    # 4. COMBINED AUGMENTATION METHODS
    # ================================================================
    
    def augment_with_noise(self,
                          X: np.ndarray,
                          y: np.ndarray,
                          augmentation_factor: int = 1,
                          snr_db: float = 30.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset with Gaussian noise only.
        
        Args:
            X: EEG data
            y: Labels
            augmentation_factor: Number of augmented copies per original
            snr_db: Signal-to-noise ratio in dB
        
        Returns:
            Augmented data and labels (original + augmented)
        """
        X_aug = []
        y_aug = []
        
        # Keep originals
        X_aug.extend(X)
        y_aug.extend(y)
        
        # Generate augmented copies
        for _ in range(augmentation_factor):
            for i in range(len(X)):
                noisy = self.add_gaussian_noise(X[i], snr_db=snr_db)
                X_aug.append(noisy)
                y_aug.append(y[i])
        
        return np.array(X_aug), np.array(y_aug)
    
    def augment_with_sliding_window(self,
                                    X: np.ndarray,
                                    y: np.ndarray,
                                    window_size_sec: float = 1.0,
                                    overlap_ratio: float = 0.5) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Augment dataset with sliding window segmentation only.
        """
        return self.sliding_window_augmentation(X, y, window_size_sec, overlap_ratio)
    
    def augment_with_channel_flip(self,
                                  X: np.ndarray,
                                  y: np.ndarray,
                                  augmentation_factor: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset with channel flipping only.
        """
        X_aug = []
        y_aug = []
        
        # Keep originals
        X_aug.extend(X)
        y_aug.extend(y)
        
        # Generate flipped copies
        for _ in range(augmentation_factor):
            for i in range(len(X)):
                flipped = self.flip_channels(X[i])
                X_aug.append(flipped)
                y_aug.append(y[i])
        
        return np.array(X_aug), np.array(y_aug)
    
    def augment_all(self,
                    X: np.ndarray,
                    y: np.ndarray,
                    augmentation_factor: int = 1,
                    snr_db: float = 30.0,
                    apply_sliding_window: bool = True,
                    apply_channel_flip: bool = True,
                    window_size_sec: float = 1.0,
                    overlap_ratio: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply all recommended augmentation techniques.
        
        This combines:
        1. Gaussian noise injection
        2. Sliding window segmentation
        3. Channel flipping
        
        Args:
            X: EEG data (n_samples, channels, time)
            y: Labels
            augmentation_factor: Number of noise/flip copies per original
            snr_db: SNR for Gaussian noise
            apply_sliding_window: Apply sliding window augmentation
            apply_channel_flip: Apply channel flip augmentation
            window_size_sec: Window size for sliding window
            overlap_ratio: Overlap for sliding window
        
        Returns:
            Fully augmented dataset
        """
        print("\n" + "="*50)
        print("DATA AUGMENTATION")
        print("="*50)
        print(f"Original data shape: {X.shape}")
        
        # Handle None labels
        if y is None:
            y = np.arange(len(X))
        
        X_current = X.copy()
        y_current = y.copy()
        
        # Step 1: Sliding window (if enabled)
        if apply_sliding_window:
            X_window, y_window = self.sliding_window_augmentation(
                X_current, y_current, window_size_sec, overlap_ratio
            )
            print(f"  Sliding window: {X_window.shape[0]} samples "
                  f"(from {X_current.shape[0]})")
            X_current = X_window
            # Ensure y_current is not None
            if y_window is not None:
                y_current = y_window
            else:
                y_current = np.arange(len(X_current))
        
        # Step 2: Channel flipping
        if apply_channel_flip:
            X_flip, y_flip = self.augment_with_channel_flip(
                X_current, y_current, augmentation_factor=1
            )
            print(f"  Channel flip: added {len(X_flip) - len(X_current)} samples")
            X_current = X_flip
            y_current = y_flip
        
        # Step 3: Gaussian noise
        if augmentation_factor > 0:
            X_noise, y_noise = self.augment_with_noise(
                X_current, y_current, augmentation_factor=augmentation_factor, snr_db=snr_db
            )
            print(f"  Gaussian noise: added {len(X_noise) - len(X_current)} samples")
            X_current = X_noise
            y_current = y_noise
        
        print(f"Final data shape: {X_current.shape}")
        print("="*50)
        
        return X_current, y_current


# Convenience function for quick augmentation
def augment_eegis_dataset(X: np.ndarray, 
                          y: np.ndarray, 
                          augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quick augmentation function specifically for EEGIS dataset.
    
    Uses recommended parameters:
    - SNR: 30 dB for Gaussian noise
    - Window: 1.0 sec with 50% overlap
    - Channel flip: enabled
    
    Args:
        X: EEG data (n_samples, 14, 128)
        y: Labels (n_samples,)
        augmentation_factor: Number of noise/flip copies per original
    
    Returns:
        Augmented data and labels
    """
    augmenter = EEGAugmentation(sampling_rate=128)
    return augmenter.augment_all(
        X, y,
        augmentation_factor=augmentation_factor,
        snr_db=30.0,
        apply_sliding_window=True,
        apply_channel_flip=True,
        window_size_sec=1.0,
        overlap_ratio=0.5
    )