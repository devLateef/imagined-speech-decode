"""
EEG Data Loader supporting multiple devices: Emotiv EPOC+, Muse, OpenBCI, NeuroSky
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union
from enum import Enum
import mne
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class DeviceType(Enum):
    """Supported EEG device types"""
    EMOTIV_EPOC = "emotiv_epoc"
    MUSE = "muse"
    OPENBCI = "openbci"
    NEUROSKY = "neurosky"
    EEGIS = "eegis"
    CUSTOM = "custom"


class EEGDataLoader:
    """
    Unified data loader for multiple EEG devices
    
    Supports:
    - Emotiv EPOC+ (14 channels, 128 Hz)
    - Muse (4 channels, 220 Hz)
    - OpenBCI (8 channels, 250 Hz)
    - NeuroSky (1 channel, 512 Hz)
    - EEGIS dataset format (14 channels, 128 Hz)
    """
    
    # Device specifications
    DEVICE_SPECS = {
        DeviceType.EMOTIV_EPOC: {
            'channels': 14,
            'sampling_rate': 128,
            'channel_names': ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                             'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
        },
        DeviceType.MUSE: {
            'channels': 4,
            'sampling_rate': 220,
            'channel_names': ['TP9', 'AF7', 'AF8', 'TP10']
        },
        DeviceType.OPENBCI: {
            'channels': 8,
            'sampling_rate': 250,
            'channel_names': ['Fp1', 'Fp2', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2']
        },
        DeviceType.NEUROSKY: {
            'channels': 1,
            'sampling_rate': 512,
            'channel_names': ['FP1']
        },
        DeviceType.EEGIS: {
            'channels': 14,
            'sampling_rate': 128,
            'channel_names': ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                             'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
        }
    }
    
    # Class names for EEGIS dataset (communication intents)
    CLASS_NAMES = {
        0: "Rest/Idle",
        1: "Ayuda (Help)",
        2: "Baño (Bath)",
        3: "Dolor (Pain)",
        4: "Gracias (Thank you)",
        5: "Hambre (Hunger)",
        6: "No",
        7: "Sed (Thirst)",
        8: "Sí (Yes)"
    }
    
    def __init__(self, device_type: DeviceType = DeviceType.EEGIS):
        """
        Initialize data loader for specific device
        
        Args:
            device_type: Type of EEG device or dataset
        """
        self.device_type = device_type
        self.specs = self.DEVICE_SPECS[device_type]
        self.n_channels = self.specs['channels']
        self.sampling_rate = self.specs['sampling_rate']
        self.channel_names = self.specs['channel_names']
        
    def load_eegis_dataset(self, data_path: Union[str, Path], 
                          use_filtered_band: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load EEGIS dataset from Mendeley Data
        
        Args:
            data_path: Path to EEGIS dataset folder
            use_filtered_band: 'delta', 'theta', 'alpha', 'beta', 'gamma', or None for raw
            
        Returns:
            X: EEG data shape (n_samples, n_channels, n_timepoints)
            y: Labels shape (n_samples,)
        """
        data_path = Path(data_path)
        
        # Map band to folder name
        band_folder = {
            'delta': 'Delta_Filtered',
            'theta': 'Theta_Filtered',
            'alpha': 'Alpha_Filtered',
            'beta': 'Beta_Filtered',
            'gamma': 'Gamma_Filtered'
        }.get(use_filtered_band or 'raw', 'Raw_Data')
        
        folder_path = data_path / band_folder
        
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        X = []
        y = []
        
        print(f"Loading EEGIS dataset from {folder_path}...")
        
        for class_id in tqdm(range(9), desc="Loading classes"):
            class_folder = folder_path / f'class_{class_id}'
            if not class_folder.exists():
                continue
                
            csv_files = list(class_folder.glob('*.csv'))
            
            for csv_file in csv_files:
                try:
                    df = pd.read_csv(csv_file, header=None)
                    eeg_data = df.values.T  # (channels, time)
                    
                    # Verify shape
                    if eeg_data.shape == (self.n_channels, 128):
                        X.append(eeg_data)
                        y.append(class_id)
                except Exception as e:
                    print(f"Error loading {csv_file}: {e}")
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Loaded {len(X)} samples, {X.shape[1]} channels, {X.shape[2]} timepoints")
        print(f"Class distribution: {np.bincount(y)}")
        
        return X, y
    
    def load_csv_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """
        Load custom CSV EEG file
        
        Expected format:
        - Rows: time points
        - Columns: channels (or first column timestamp, then channels)
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            eeg_data: Shape (n_channels, n_samples)
        """
        df = pd.read_csv(file_path)
        
        # Remove non-numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data = df[numeric_cols].values
        
        # Determine orientation
        if data.shape[0] < data.shape[1]:
            # More columns than rows - likely (time, channels)
            eeg_data = data.T
        else:
            # More rows than columns - likely (time, channels) as well
            eeg_data = data.T
        
        print(f"Loaded {eeg_data.shape[0]} channels, {eeg_data.shape[1]} samples")
        
        return eeg_data
    
    def load_openbci_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """
        Load OpenBCI text file format
        
        OpenBCI files have 8-16 channels with timestamp as first column
        """
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Find first non-comment line
        data_start = 0
        for i, line in enumerate(lines):
            if not line.startswith('%'):
                data_start = i
                break
        
        data = np.loadtxt(file_path, delimiter=',', skiprows=data_start)
        
        # Remove timestamp column (first column) if present
        if data.shape[1] > 8:
            eeg_data = data[:, 1:9].T
        else:
            eeg_data = data.T
        
        return eeg_data
    
    def load_muse_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Load Muse CSV format"""
        df = pd.read_csv(file_path)
        
        # Muse channel names
        muse_channels = ['TP9', 'AF7', 'AF8', 'TP10']
        available = [ch for ch in muse_channels if ch in df.columns]
        
        if not available:
            available = df.select_dtypes(include=[np.number]).columns[:4]
        
        eeg_data = df[available].values.T
        
        return eeg_data
    
    def load_emotiv_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Load Emotiv CSV format"""
        df = pd.read_csv(file_path)
        
        emotiv_channels = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                          'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
        
        available = [ch for ch in emotiv_channels if ch in df.columns]
        
        if not available:
            available = df.select_dtypes(include=[np.number]).columns[:14]
        
        eeg_data = df[available].values.T
        
        return eeg_data
    
    def get_class_names(self) -> Dict[int, str]:
        """Get class names for communication intents"""
        return self.CLASS_NAMES.copy()
    
    @staticmethod
    def create_sample_data(n_samples: int = 100, 
                          n_channels: int = 14,
                          n_timepoints: int = 128,
                          n_classes: int = 9) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create synthetic EEG data for testing
        
        Args:
            n_samples: Number of samples
            n_channels: Number of channels
            n_timepoints: Number of time points
            n_classes: Number of classes
            
        Returns:
            X: Synthetic EEG data
            y: Synthetic labels
        """
        np.random.seed(42)
        
        X = np.random.randn(n_samples, n_channels, n_timepoints) * 0.3
        y = np.random.randint(0, n_classes, n_samples)
        
        # Add class-specific patterns
        t = np.arange(n_timepoints) / 128  # 128 Hz sampling
        
        for i in range(n_samples):
            class_pattern = (y[i] / n_classes) * 2 - 1
            
            # Alpha rhythm (8-12 Hz)
            alpha = 0.5 * np.sin(2 * np.pi * 10 * t) * (1 + class_pattern * 0.5)
            # Beta rhythm (13-30 Hz)
            beta = 0.3 * np.sin(2 * np.pi * 20 * t) * (1 + class_pattern)
            
            for ch in range(min(4, n_channels)):
                X[i, ch, :] += alpha + beta + 0.1 * np.random.randn(n_timepoints)
        
        return X, y