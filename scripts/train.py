#!/usr/bin/env python
"""
Training script for EEG-BCI assistive communication models

Usage:
    python -m eeg_bci_assistive.scripts.train --data_path ./data --epochs 50
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from imagined_speech_decoder.utils.metrics import MetricsTracker, compute_metrics
from imagined_speech_decoder.interpretability.visualization import plot_training_history
from imagined_speech_decoder.core.data_loader import EEGDataLoader, DeviceType
from imagined_speech_decoder.models.hybrid_cnn_rnn import HybridCNNRNN
from imagined_speech_decoder.models.eegnet import EEGNet
from imagined_speech_decoder.models.interpretable_model import InterpretableEEGModel


def parse_args():
    parser = argparse.ArgumentParser(description='Train EEG-BCI model')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to EEG dataset')
    parser.add_argument('--device', type=str, default='eegis',
                       choices=['eegis', 'emotiv_epoc', 'muse', 'openbci', 'neurosky'],
                       help='Device type')
    parser.add_argument('--band', type=str, default='alpha',
                       choices=['raw', 'delta', 'theta', 'alpha', 'beta', 'gamma'],
                       help='Frequency band to use (for EEGIS dataset)')
    
    # Model arguments
    parser.add_argument('--model_type', type=str, default='hybrid',
                       choices=['hybrid', 'simple', 'eegnet', 'interpretable'],
                       help='Model architecture')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split ratio')
    parser.add_argument('--test_split', type=float, default=0.1,
                       help='Test split ratio')
    
    # Other arguments
    parser.add_argument('--save_path', type=str, default='./models',
                       help='Path to save model')
    parser.add_argument('--use_llm', action='store_true',
                       help='Enable LLM for response generation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("="*60)
    print("EEG-BCI MODEL TRAINING")
    print("="*60)
    print(f"Data path: {args.data_path}")
    print(f"Device: {args.device}")
    print(f"Model type: {args.model_type}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print("="*60)
    
    # Load data
    print("\n📂 Loading data...")
    loader = EEGDataLoader(device_type=args.device if hasattr(args, 'device') else 'standard')
    try:
        X, y = loader.load_data(args.data_path, band=args.band if hasattr(args, 'band') else None)
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please ensure your data path is correct")
        sys.exit(1)
    
    print(f"Data shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Preprocess
    print("\n🔧 Preprocessing data...")
    from imagined_speech_decoder.core.preprocessing import EEGPreprocessor
    preprocessor = EEGPreprocessor(sampling_rate=128)
    X_processed = []
    for sample in X:
        X_processed.append(preprocessor.preprocess(sample))
    X = np.array(X_processed)
    
    # Split data
    print("\n📊 Splitting data...")
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_split, stratify=y, random_state=args.seed
    )
    
    # Second split: train vs val
    val_ratio = args.val_split / (1 - args.test_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=args.seed
    )
    
    print(f"Train: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")
    
    # Create model
    print("\n🏗️ Creating model...")
    n_classes = len(np.unique(y))
    
    if args.model_type == 'hybrid':
        from imagined_speech_decoder.models.hybrid_cnn_rnn import HybridCNNRNN
        model = HybridCNNRNN(
            n_channels=X.shape[1],
            n_samples=X.shape[2],
            n_classes=n_classes,
            dropout_rate=args.dropout
        )
    elif args.model_type == 'simple':
        from imagined_speech_decoder.models.hybrid_cnn_rnn import SimpleEEGNet
        model = SimpleEEGNet(
            n_channels=X.shape[1],
            n_samples=X.shape[2],
            n_classes=n_classes,
            dropout_rate=args.dropout
        )
    elif args.model_type == 'eegnet':
        from imagined_speech_decoder.models.eegnet import EEGNet
        model = EEGNet(
            n_channels=X.shape[1],
            n_samples=X.shape[2],
            n_classes=n_classes,
            dropout_rate=args.dropout
        )
    elif args.model_type == 'interpretable':
        from imagined_speech_decoder.models.interpretable_model import InterpretableEEGModel
        model = InterpretableEEGModel(
            n_channels=X.shape[1],
            n_samples=X.shape[2],
            n_classes=n_classes,
            dropout_rate=args.dropout
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    print("\n🏋️ Training model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Create data loaders
    from torch.utils.data import DataLoader, TensorDataset
    
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )
    criterion = torch.nn.CrossEntropyLoss()
    
    # Training loop
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0
    best_model_state = None
    
    print("\n" + "-"*50)
    
    for epoch in range(args.epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(batch_y).sum().item()
        
        train_acc = train_correct / len(train_dataset)
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(batch_y).sum().item()
        
        val_acc = val_correct / len(val_dataset)
        
        # Update history
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_acc'].append(val_acc)
        
        # Update scheduler
        scheduler.step(history['val_loss'][-1])
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%}")
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    print("-"*50)
    print(f"✅ Training complete! Best validation accuracy: {best_val_acc:.2%}")
    
    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    model.eval()
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    predictions = []
    confidences = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            predictions.extend(preds.cpu().numpy())
            confidences.extend(probs.max(dim=1)[0].cpu().numpy())
    
    predictions = np.array(predictions)
    test_acc = (predictions == y_test).mean()
    
    print(f"Test accuracy: {test_acc:.2%}")
    print(f"Average confidence: {np.mean(confidences):.2%}")
    
    # Compute per-class accuracy
    print("\n📊 Per-class accuracy:")
    class_names = [f"Class_{i}" for i in range(n_classes)]
    for class_id in range(len(class_names)):
        mask = y_test == class_id
        if mask.sum() > 0:
            class_acc = (predictions[mask] == class_id).mean()
            print(f"  {class_id}: {class_names[class_id]:15s} - {class_acc:.2%}")
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history, save_path='training_history.png')
    
    # Save model
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / f"{args.device}_{args.model_type}_model.pt"
    
    torch.save({
        'model_state_dict': best_model_state,
        'model_type': args.model_type,
        'n_channels': X.shape[1],
        'n_samples': X.shape[2],
        'n_classes': n_classes,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'history': history,
        'device_type': args.device,
        'band': args.band
    }, model_path)
    
    print(f"\n✅ Model saved to {model_path}")
    
    # Save results summary
    results = {
        'test_accuracy': float(test_acc),
        'best_val_accuracy': float(best_val_acc),
        'n_train_samples': len(X_train),
        'n_val_samples': len(X_val),
        'n_test_samples': len(X_test),
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'model_type': args.model_type,
        'device_type': args.device
    }
    
    import json
    with open(save_path / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Training complete!")
    
    return model, history, test_acc


if __name__ == "__main__":
    main()