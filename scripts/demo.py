#!/usr/bin/env python
"""
Interactive demo for EEG-BCI assistive communication system

Usage:
    python -m eeg_bci_assistive.scripts.demo --model_path ./models/model.pt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import time
from typing import Optional, Dict, Any, Tuple

from imagined_speech_decoder.models.hybrid_cnn_rnn import HybridCNNRNN
from imagined_speech_decoder.interpretability.explainer import EEGModelExplainer
from imagined_speech_decoder.llm.ollama_client import OllamaClient, LLMConfig


def parse_args():
    parser = argparse.ArgumentParser(description='Demo EEG-BCI system')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--device', type=str, default='eegis',
                       help='Device type')
    parser.add_argument('--use_llm', action='store_true',
                       help='Enable LLM for response generation')
    parser.add_argument('--explain', action='store_true',
                       help='Enable explanations for predictions')
    parser.add_argument('--simulate', action='store_true',
                       help='Generate simulated EEG data for testing')
    
    return parser.parse_args()


class EEGDemo:
    """
    Interactive demo for EEG-BCI assistive communication system.
    
    Provides a real-time simulation of EEG-based communication
    with visualization, explanation, and LLM integration.
    """
    
    def __init__(self, model_path: str, device_type: str = 'eegis',
                 use_llm: bool = False, enable_explanations: bool = False):
        self.model_path = model_path
        self.device_type = device_type
        self.use_llm = use_llm
        self.enable_explanations = enable_explanations
        
        # Note: create_assistive_system needs to be implemented
        # For now, storing basic parameters
        self.model = None
        self.n_channels = 14
        self.n_samples = 128
        self.n_classes = 9
        
        # Load model
        try:
            self.model = torch.load(model_path)
        except Exception as e:
            print(f"Warning: Could not load model from {model_path}: {e}")
        
        # Initialize explainer if needed
        self.explainer = None
        if enable_explanations:
            self._init_explainer()
        
        # Initialize LLM
        self.llm_client = None
        if use_llm:
            self.llm_client = OllamaClient(LLMConfig())
        
        # Statistics
        self.stats = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'avg_confidence': 0,
            'response_times': []
        }
        
        # Background data for SHAP
        self.background_data = None
    
    def _init_explainer(self):
        """Initialize the model explainer."""
        # TODO: Implement explainer initialization when system is available
        if self.model is not None:
            self.explainer = EEGModelExplainer(
                self.model,
                n_channels=self.n_channels,
                n_samples=self.n_samples,
                channel_names=[f"Ch_{i}" for i in range(self.n_channels)],
                sampling_rate=128
            )
        
            # Generate dummy background data
            self.background_data = np.random.randn(50, self.n_channels, self.n_samples)
    
    def simulate_eeg_sample(self, class_id: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        Generate a simulated EEG sample.
        
        Args:
            class_id: Specific class to simulate (None = random)
        
        Returns:
            Tuple of (simulated EEG data, class_id)
        """
        if class_id is None:
            class_id = np.random.randint(0, self.n_classes)
        
        # Generate sample using basic simulation
        X = np.random.randn(self.n_channels, self.n_samples) * 0.5
        
        # Add class-specific pattern
        class_pattern = (class_id / self.n_classes) * 2 - 1
        X[:, :] += class_pattern * 0.5
        
        return X, class_id
    
    def predict_and_respond(self, eeg_sample: np.ndarray, 
                           true_label: Optional[int] = None) -> Dict[str, Any]:
        """
        Make prediction and generate response.
        
        Args:
            eeg_sample: EEG data to classify
            true_label: Optional true label for accuracy tracking
        
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Simple inference: if model loaded, use it, otherwise random prediction
        if self.model is not None:
            try:
                eeg_tensor = torch.from_numpy(eeg_sample).unsqueeze(0).float()
                with torch.no_grad():
                    logits = self.model(eeg_tensor)
                    confidence = float(torch.softmax(logits, dim=1).max().item())
                    class_id = int(logits.argmax(dim=1).item())
            except Exception as e:
                print(f"Model inference failed: {e}")
                class_id = np.random.randint(0, self.n_classes)
                confidence = np.random.rand()
        else:
            class_id = np.random.randint(0, self.n_classes)
            confidence = np.random.rand()
        
        # Create intent dictionary
        intent = {
            'class_id': class_id,
            'class_name': f'Class_{class_id}'
        }
        
        # Generate response
        if self.use_llm and self.llm_client:
            response = f"Predicted class: {intent['class_name']} (confidence: {confidence:.2f})"
        else:
            response = f"Decoded intent: {intent['class_name']} with confidence {confidence:.2f}"
        
        inference_time = time.time() - start_time
        
        # Update statistics
        self.stats['total_predictions'] += 1
        self.stats['avg_confidence'] = (
            (self.stats['avg_confidence'] * (self.stats['total_predictions'] - 1) + confidence) /
            self.stats['total_predictions']
        )
        self.stats['response_times'].append(inference_time)
        
        result = {
            'intent': intent,
            'confidence': confidence,
            'response': response,
            'inference_time': inference_time,
            'true_label': true_label,
            'correct': true_label is not None and intent['class_id'] == true_label
        }
        
        if result['correct']:
            self.stats['correct_predictions'] += 1
        
        return result
    
    def explain_prediction(self, eeg_sample: np.ndarray) -> Dict[str, Any]:
        """Generate explanation for the prediction."""
        if not self.enable_explanations or self.explainer is None:
            return {'error': 'Explanations not enabled'}
        
        return self.explainer.generate_full_report(
            eeg_sample, self.background_data
        )
    
    def print_stats(self):
        """Print performance statistics."""
        print("\n" + "="*50)
        print("PERFORMANCE STATISTICS")
        print("="*50)
        print(f"Total predictions: {self.stats['total_predictions']}")
        
        if self.stats['total_predictions'] > 0:
            accuracy = self.stats['correct_predictions'] / self.stats['total_predictions']
            print(f"Accuracy: {accuracy:.2%}")
            print(f"Average confidence: {self.stats['avg_confidence']:.2%}")
            print(f"Average inference time: {np.mean(self.stats['response_times'])*1000:.1f} ms")
    
    def run_interactive(self, simulate: bool = True):
        """
        Run interactive demo.
        
        Args:
            simulate: Generate simulated EEG data (True) or expect real input
        """
        print("\n" + "="*60)
        print("EEG-BCI ASSISTIVE COMMUNICATION DEMO")
        print("="*60)
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device_type}")
        print(f"LLM: {'Enabled' if self.use_llm else 'Disabled'}")
        print(f"Explanations: {'Enabled' if self.enable_explanations else 'Disabled'}")
        print("="*60)
        
        print("\nAvailable commands:")
        print("  t - Test with random sample")
        print("  s - Test specific class (0-8)")
        print("  e - Explain last prediction")
        print("  c - Show confusion/statistics")
        print("  q - Quit")
        
        if simulate:
            print("\n💡 Running in simulation mode - generating synthetic EEG data")
        
        last_result = None
        last_eeg = None
        
        while True:
            try:
                cmd = input("\n> ").strip().lower()
                
                if cmd == 'q':
                    break
                
                elif cmd == 't':
                    # Test with random sample
                    if simulate:
                        eeg_sample, true_label = self.simulate_eeg_sample()
                    else:
                        print("Enter EEG data path or 'random' for simulation:")
                        # In real usage, you'd read from file or hardware
                        continue
                    
                    # Predict
                    result = self.predict_and_respond(eeg_sample, true_label)
                    last_result = result
                    last_eeg = eeg_sample
                    
                    # Display results
                    print(f"\n📊 PREDICTION RESULTS")
                    print(f"   True label: {result['intent']['name'] if result['true_label'] is not None else 'Unknown'}")
                    print(f"   Predicted: {result['intent']['name']}")
                    print(f"   Confidence: {result['confidence']:.2%}")
                    print(f"   Correct: {'✓' if result['correct'] else '✗'}")
                    print(f"   Inference time: {result['inference_time']*1000:.1f} ms")
                    print(f"\n💬 Response: {result['response']}")
                
                elif cmd == 's':
                    # Test specific class
                    try:
                        class_id = int(input("Enter class ID (0-8): "))
                        if 0 <= class_id <= 8:
                            eeg_sample, true_label = self.simulate_eeg_sample(class_id)
                            result = self.predict_and_respond(eeg_sample, true_label)
                            last_result = result
                            last_eeg = eeg_sample
                            
                            print(f"\n📊 PREDICTION RESULTS")
                            print(f"   True label: {result['intent']['name']}")
                            print(f"   Predicted: {result['intent']['name']}")
                            print(f"   Confidence: {result['confidence']:.2%}")
                            print(f"   Correct: {'✓' if result['correct'] else '✗'}")
                            print(f"\n💬 Response: {result['response']}")
                        else:
                            print("Class ID must be between 0 and 8")
                    except ValueError:
                        print("Invalid input")
                
                elif cmd == 'e':
                    # Explain last prediction
                    if last_eeg is None:
                        print("No prediction to explain. Run 't' first.")
                        continue
                    
                    if not self.enable_explanations:
                        print("Explanations not enabled. Run with --explain flag.")
                        continue
                    
                    print("\n🔍 Generating explanation...")
                    explanation = self.explain_prediction(last_eeg)
                    
                    if 'error' in explanation:
                        print(f"Error: {explanation['error']}")
                    else:
                        print(f"\n📋 EXPLANATION")
                        print(f"   Most important channels: {', '.join(explanation['summary']['top_channels'])}")
                        print(f"   Peak neural activity: {explanation['summary']['peak_neural_activity_ms']:.1f} ms")
                        print(f"   Attention peaks: {[f'{t:.0f}ms' for t in explanation['summary']['peak_attention_ms']]}")
                        print(f"\n   Explanation report saved to explanation_report.png")
                
                elif cmd == 'c':
                    # Show statistics
                    self.print_stats()
                
                else:
                    print(f"Unknown command: {cmd}")
                    print("Commands: t, s, e, c, q")
            
            except KeyboardInterrupt:
                print("\n\nInterrupted by user")
                break
            except Exception as e:
                print(f"Error: {e}")
        
        # Final statistics
        print("\n" + "="*60)
        print("DEMO COMPLETE")
        print("="*60)
        self.print_stats()


def main():
    args = parse_args()
    
    # Check if model exists
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        return
    
    # Run demo
    demo = EEGDemo(
        model_path=args.model_path,
        device_type=args.device,
        use_llm=args.use_llm,
        enable_explanations=args.explain
    )
    
    demo.run_interactive(simulate=args.simulate)


if __name__ == "__main__":
    main()