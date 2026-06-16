"""
Inference script for trained EEGIS model
Use this to make predictions on new EEG data after training
"""

import numpy as np
import torch
from pathlib import Path
import pandas as pd
import json


class EEGInference:
    """Inference wrapper for trained EEG model"""
    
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
    
    def __init__(self, model, model_weights_path, device='cuda'):
        """
        Initialize inference engine
        
        Args:
            model: PyTorch model instance
            model_weights_path: Path to saved model weights
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        
        # Load weights
        weights = torch.load(model_weights_path, map_location=self.device)
        self.model.load_state_dict(weights)
        self.model.eval()
        
        print(f"✅ Model loaded from {model_weights_path}")
        print(f"Device: {self.device}")
    
    def preprocess_sample(self, eeg_sample):
        """
        Preprocess a single EEG sample
        
        Args:
            eeg_sample: numpy array of shape (n_channels, n_samples)
            
        Returns:
            preprocessed sample
        """
        # Remove DC component
        eeg_sample = eeg_sample - eeg_sample.mean(axis=1, keepdims=True)
        
        # Normalize
        std = eeg_sample.std(axis=1, keepdims=True)
        std[std < 1e-6] = 1
        eeg_sample = eeg_sample / std
        
        return eeg_sample
    
    def predict_single(self, eeg_sample, return_confidence=True):
        """
        Predict class for a single EEG sample
        
        Args:
            eeg_sample: numpy array of shape (14, 128) for EEGIS
            return_confidence: return class probabilities
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess
        eeg_sample = self.preprocess_sample(eeg_sample)
        
        # Convert to tensor
        x = torch.FloatTensor(eeg_sample).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
        
        # Get predictions
        pred_class = torch.argmax(probs, dim=1).item()
        pred_prob = probs[0, pred_class].item()
        
        result = {
            'class_id': pred_class,
            'class_name': self.CLASS_NAMES[pred_class],
            'confidence': pred_prob
        }
        
        if return_confidence:
            result['all_probabilities'] = {
                self.CLASS_NAMES[i]: probs[0, i].item() 
                for i in range(probs.shape[1])
            }
        
        return result
    
    def predict_batch(self, eeg_samples):
        """
        Predict classes for multiple EEG samples
        
        Args:
            eeg_samples: numpy array of shape (n_samples, n_channels, n_timepoints)
            
        Returns:
            List of prediction dictionaries
        """
        # Preprocess all samples
        eeg_samples_processed = np.array([
            self.preprocess_sample(sample) for sample in eeg_samples
        ])
        
        # Convert to tensor
        x = torch.FloatTensor(eeg_samples_processed).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
        
        # Get predictions
        pred_classes = torch.argmax(probs, dim=1).cpu().numpy()
        
        results = []
        for i, pred_class in enumerate(pred_classes):
            results.append({
                'class_id': int(pred_class),
                'class_name': self.CLASS_NAMES[int(pred_class)],
                'confidence': probs[i, pred_class].item(),
                'all_probabilities': {
                    self.CLASS_NAMES[j]: probs[i, j].item() 
                    for j in range(probs.shape[1])
                }
            })
        
        return results
    
    def load_csv_sample(self, csv_path):
        """
        Load EEG sample from CSV file
        
        Args:
            csv_path: Path to CSV file (channels × samples)
            
        Returns:
            EEG data as numpy array (channels, samples)
        """
        df = pd.read_csv(csv_path, header=None)
        return df.values.T  # Transpose to get (channels, samples)
    
    def predict_from_csv(self, csv_path):
        """
        Predict from CSV file
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            Prediction result
        """
        eeg_sample = self.load_csv_sample(csv_path)
        return self.predict_single(eeg_sample)


def create_inference_example():
    """
    Example of how to use the inference engine
    
    This is a template - modify paths and model type as needed
    """
    # Imports in a function to avoid circular dependencies
    import sys
    from pathlib import Path
    
    # Configuration
    MODEL_TYPE = 'hybrid'  # or 'simple'
    BAND = 'alpha'
    MODEL_PATH = Path('/kaggle/output') / f'{MODEL_TYPE}_model_{BAND}.pt'
    
    # Create model (you would import from your actual models)
    # For this example, we'll show the structure
    print(f"""
    Example usage:
    
    # Step 1: Import your model
    from kaggle_notebook import HybridCNNRNN
    
    # Step 2: Create model instance
    model = HybridCNNRNN(
        n_channels=14,
        n_samples=128,
        n_classes=9,
        dropout_rate=0.3
    )
    
    # Step 3: Create inference engine
    inference = EEGInference(
        model=model,
        model_weights_path='{MODEL_PATH}',
        device='cuda'
    )
    
    # Step 4: Make predictions
    # Single sample
    eeg_data = np.random.randn(14, 128)  # Your EEG data
    result = inference.predict_single(eeg_data)
    print(f"Predicted: {{result['class_name']}} (confidence: {{result['confidence']:.2%}})")
    
    # Batch
    eeg_batch = np.random.randn(5, 14, 128)
    results = inference.predict_batch(eeg_batch)
    for i, r in enumerate(results):
        print(f"Sample {{i}}: {{r['class_name']}} ({{r['confidence']:.2%}})")
    
    # From CSV
    result = inference.predict_from_csv('path/to/sample.csv')
    print(result)
    """)


if __name__ == '__main__':
    print("EEG Inference Script")
    print("=" * 60)
    print("\nUsage: Import this module and use EEGInference class")
    print("\nSee create_inference_example() for usage patterns")
    create_inference_example()
