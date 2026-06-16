#!/usr/bin/env python
"""
Evaluation script for EEG-BCI assistive communication models

Usage:
    python -m imagined_speech_decoder.scripts.evaluate --model_path ./models/model.pt --data_path ./data
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from imagined_speech_decoder.models.hybrid_cnn_rnn import HybridCNNRNN
from imagined_speech_decoder.utils.metrics import compute_metrics, per_class_accuracy
from imagined_speech_decoder.interpretability.visualization import (
    plot_confusion_matrix,
    plot_channel_importance,
    plot_temporal_attention
)
from imagined_speech_decoder.core.data_loader import EEGDataLoader, DeviceType
from imagined_speech_decoder.models.interpretable_model import InterpretableEEGModel
from imagined_speech_decoder.interpretability.explainer import EEGModelExplainer


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate EEG-BCI model')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to test data')
    parser.add_argument('--device', type=str, default='eegis',
                       help='Device type')
    parser.add_argument('--band', type=str, default='alpha',
                       help='Frequency band for EEGIS data')
    parser.add_argument('--explain', action='store_true',
                       help='Generate explanations for predictions')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*60)
    print("EEG-BCI MODEL EVALUATION")
    print("="*60)
    print(f"Model: {args.model_path}")
    print(f"Data: {args.data_path}")
    print("="*60)
    
    # Initialize system
    # loader = EEGDataLoader(device_type=args.device if hasattr(args, 'device') else 'standard')
    loader = EEGDataLoader(device_type=DeviceType.STANDARD)
    
    # Load test data
    print("\n📂 Loading test data...")
    try:
        X_test, y_test = loader.load_data(args.data_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)
    
    # Preprocess
    print("\n🔧 Preprocessing test data...")
    # Skip preprocessing for now - data already preprocessed during loading
    
    print(f"Test data shape: {X_test.shape}")
    print(f"Class distribution: {np.bincount(y_test)}")
    
    # Load model
    print("\n📂 Loading model...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    n_channels = checkpoint.get('n_channels', X_test.shape[1])
    n_samples = checkpoint.get('n_samples', X_test.shape[2])
    n_classes = checkpoint.get('n_classes', len(np.unique(y_test)))
    
    # Create model
    model_type = checkpoint.get('model_type', 'hybrid')
    
    if model_type == 'hybrid':
        from imagined_speech_decoder.models.hybrid_cnn_rnn import HybridCNNRNN
        model = HybridCNNRNN(n_channels, n_samples, n_classes)
    elif model_type == 'simple':
        from imagined_speech_decoder.models.hybrid_cnn_rnn import SimpleEEGNet
        model = SimpleEEGNet(n_channels, n_samples, n_classes)
    elif model_type == 'eegnet':
        from imagined_speech_decoder.models.eegnet import EEGNet
        model = EEGNet(n_channels, n_samples, n_classes)
    else:
        from imagined_speech_decoder.models.interpretable_model import InterpretableEEGModel
        model = InterpretableEEGModel(n_channels, n_samples, n_classes)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded: {model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Run evaluation
    print("\n📊 Running evaluation...")
    
    from torch.utils.data import DataLoader, TensorDataset
    
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    all_preds = []
    all_labels = []
    all_confidences = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            all_confidences.extend(probs.max(dim=1)[0].cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_confidences = np.array(all_confidences)
    
    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds)
    per_class = per_class_accuracy(all_labels, all_preds)
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    print(f"Cohen's Kappa: {metrics['kappa']:.4f}")
    print(f"Average Confidence: {all_confidences.mean():.2%}")
    
    print("\n" + "-"*40)
    print("Per-Class Accuracy:")
    print("-"*40)
    
    class_names = {i: f"Class_{i}" for i in range(len(np.unique(y_test)))}
    for class_id, acc in per_class.items():
        name = class_names.get(class_id, f"Class_{class_id}")
        print(f"  {class_id}: {name:15s} - {acc:.2%}")
    
    # Classification report
    print("\n" + "-"*40)
    print("Classification Report:")
    print("-"*40)
    
    target_names = [class_names.get(i, f"Class_{i}") for i in range(len(class_names))]
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    # Confusion matrix
    print("\n📊 Generating confusion matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(all_labels, all_preds, target_names, 
                         title=f"Confusion Matrix - Accuracy: {metrics['accuracy']:.2%}",
                         save_path='confusion_matrix.png')
    
    # Generate explanations if requested
    if args.explain:
        print("\n🔍 Generating explanations for sample predictions...")
        
        from imagined_speech_decoder.interpretability.explainer import EEGModelExplainer
        
        explainer = EEGModelExplainer(
            model,
            n_channels=n_channels,
            n_samples=n_samples,
            channel_names=[f"Ch_{i}" for i in range(X_test.shape[1])],
            sampling_rate=128
        )
        
        # Use first 50 samples as background for SHAP
        background_data = X_test[:50]
        
        # Explain a few samples
        n_explain = min(5, len(X_test))
        for i in range(n_explain):
            print(f"\n{'='*40}")
            print(f"Explanation for Sample {i+1}:")
            print(f"True label: {class_names.get(y_test[i], y_test[i])}")
            print(f"Predicted: {class_names.get(all_preds[i], all_preds[i])}")
            print(f"Confidence: {all_confidences[i]:.2%}")
            
            # Generate full report
            report = explainer.generate_full_report(
                X_test[i], background_data,
                save_path=f'explanation_sample_{i+1}.png'
            )
            
            print(f"Top channels: {', '.join(report['summary']['top_channels'])}")
            print(f"Peak neural activity: {report['summary']['peak_neural_activity_ms']:.1f} ms")
    
    # Save results
    import json
    results = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1_score': float(metrics['f1_score']),
        'kappa': float(metrics['kappa']),
        'per_class_accuracy': {int(k): float(v) for k, v in per_class.items()},
        'n_test_samples': len(X_test),
        'model_path': args.model_path
    }
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Evaluation complete!")
    print("Results saved to evaluation_results.json")
    print("Confusion matrix saved to confusion_matrix.png")
    
    if args.explain:
        print("Explanations saved to explanation_sample_*.png")


if __name__ == "__main__":
    main()