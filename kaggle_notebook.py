"""
Kaggle Notebook for EEGIS Dataset Training
Imports from the eeg_bci_assistive package — no redefinitions.

Setup:
  1. Add EEGIS dataset to the notebook
  2. Upload your repo as a Kaggle dataset or install via:
       !pip install -e /kaggle/input/your-repo-dataset/
  3. Run all cells
"""

# =============================================================================
# CELL 1 — INSTALL & IMPORTS
# =============================================================================
import os, sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# --- Mount your package (adjust path to wherever you uploaded the repo) ---
REPO_PATH = '/kaggle/input/eeg-bci-repo'   # change if needed
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from core.data_loader    import EEGDataLoader, DeviceType
from core.augmentation   import EEGAugmentation
from core.preprocessing  import EEGPreprocessor
from models.eegnet       import EEGNet
from models.hybrid_cnn_rnn    import HybridCNNRNN, SimpleEEGNet
from models.interpretable_model import InterpretableEEGModel
from utils.config        import Config, get_device
from utils.metrics       import MetricsTracker, compute_metrics

print("✅ All imports OK")


# =============================================================================
# CELL 2 — CONFIGURATION
# =============================================================================
DATASET_PATH = Path('/kaggle/input/datasets/olatayolateef/eegis-dataset/EEGIS')
OUTPUT_PATH  = Path('/kaggle/output')
os.makedirs(OUTPUT_PATH, exist_ok=True)

# --- Training knobs ---
ALL_BANDS  = ['raw', 'delta', 'theta', 'alpha', 'beta', 'gamma']
ALL_MODELS = ['simple', 'hybrid', 'eegnet', 'interpretable']

EPOCHS      = 20
BATCH_SIZE  = 32
LR          = 0.001
VAL_SPLIT   = 0.2
TEST_SPLIT  = 0.1
DROPOUT     = 0.3
SEED        = 42
USE_AUG     = True

cfg = Config()
cfg.training.epochs               = EPOCHS
cfg.training.batch_size           = BATCH_SIZE
cfg.training.learning_rate        = LR
cfg.training.validation_split     = VAL_SPLIT
cfg.model.dropout_rate            = DROPOUT

device = get_device()
print(f"Device: {device}")
print(f"Bands : {ALL_BANDS}")
print(f"Models: {ALL_MODELS}")


# =============================================================================
# CELL 3 — MODEL FACTORY
# =============================================================================
def build_model(model_type: str, n_channels: int, n_samples: int,
                n_classes: int, dropout: float) -> torch.nn.Module:
    """
    Single place to add/remove model types.
    To add a new model: define it in models/, import it above, add an elif here.
    """
    if model_type == 'simple':
        return SimpleEEGNet(n_channels, n_samples, n_classes, dropout)
    elif model_type == 'hybrid':
        return HybridCNNRNN(n_channels, n_samples, n_classes, dropout_rate=dropout)
    elif model_type == 'eegnet':
        return EEGNet(n_channels, n_samples, n_classes, dropout_rate=dropout)
    elif model_type == 'interpretable':
        return InterpretableEEGModel(n_channels, n_samples, n_classes, dropout_rate=dropout)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# =============================================================================
# CELL 4 — TRAINING HELPERS
# =============================================================================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    tracker = MetricsTracker()

    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)

        out  = model(X_b)
        # InterpretableEEGModel / SelfExplaining return (logits, concepts) tuple
        logits = out[0] if isinstance(out, tuple) else out
        loss = criterion(logits, y_b)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1).cpu().numpy()
        tracker.update(preds, y_b.cpu().numpy(), loss.item())

    return tracker.compute()


def validate(model, loader, criterion):
    model.eval()
    tracker = MetricsTracker()

    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)

            out    = model(X_b)
            logits = out[0] if isinstance(out, tuple) else out
            loss   = criterion(logits, y_b)

            preds  = logits.argmax(dim=1).cpu().numpy()
            tracker.update(preds, y_b.cpu().numpy(), loss.item())

    return tracker.compute()


def compute_saliency_map(model, eeg_sample, class_idx):
    """Gradient-based saliency — works for all model types."""
    model.eval()
    t = torch.FloatTensor(eeg_sample).unsqueeze(0).to(device)
    t.requires_grad_(True)

    with torch.enable_grad():
        out    = model(t)
        logits = out[0] if isinstance(out, tuple) else out
        logits[0, class_idx].backward()

    if t.grad is None:
        raise RuntimeError("Gradient is None — check model graph for detach() calls.")

    return torch.abs(t.grad[0]).detach().cpu().numpy()


def train_one_model(model_type, n_classes, X_train, y_train,
                    X_val, y_val, n_channels, n_samples):
    """Train a single model, return results dict."""
    model = build_model(model_type, n_channels, n_samples, n_classes, DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  🔧 {model_type.upper()} | {n_params:,} params")

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_ds   = TensorDataset(torch.FloatTensor(X_val),   torch.LongTensor(y_val))
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ld   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=cfg.training.scheduler_patience,
        factor=cfg.training.scheduler_factor
    )
    criterion = torch.nn.CrossEntropyLoss()

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc, best_state = 0.0, None
    patience_counter = 0

    for epoch in range(EPOCHS):
        tr  = train_epoch(model, train_ld, optimizer, criterion)
        val = validate(model, val_ld, criterion)

        history['train_loss'].append(tr['loss'])
        history['train_acc'].append(tr['accuracy'])
        history['val_loss'].append(val['loss'])
        history['val_acc'].append(val['accuracy'])

        print(f"    [{epoch+1:02d}/{EPOCHS}] "
              f"train_loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} | "
              f"val_loss={val['loss']:.4f} acc={val['accuracy']:.4f}")

        scheduler.step(val['loss'])

        if val['accuracy'] > best_val_acc:
            best_val_acc = val['accuracy']
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.early_stopping_patience:
                print(f"    ⏹  Early stop at epoch {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    return {'model': model, 'best_val_acc': best_val_acc,
            'history': history, 'n_params': n_params}


# =============================================================================
# CELL 5 — VISUALISATION HELPERS
# =============================================================================
def save_training_history(history, band, model_type):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(history['train_loss']) + 1)
    ax1.plot(ep, history['train_loss'], label='Train'); ax1.plot(ep, history['val_loss'], label='Val')
    ax1.set_title(f'{band.upper()} [{model_type}] Loss'); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(ep, history['train_acc'],  label='Train'); ax2.plot(ep, history['val_acc'],  label='Val')
    ax2.set_title(f'{band.upper()} [{model_type}] Accuracy'); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / f'history_{band}_{model_type}.png', dpi=150)
    plt.close()


def save_confusion_matrix(y_true, y_pred, class_names, band, model_type):
    from sklearn.metrics import confusion_matrix
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f'{band.upper()} [{model_type}] Confusion Matrix')
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / f'cm_{band}_{model_type}.png', dpi=150)
    plt.close()


def save_channel_importance(channel_names, scores, band, model_type):
    idx   = np.argsort(scores)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([channel_names[i] for i in idx], scores[idx],
            color=plt.cm.get_cmap('viridis')(np.linspace(0.2, 0.8, len(idx))))
    ax.set_title(f'{band.upper()} [{model_type}] Channel Importance')
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / f'ch_importance_{band}_{model_type}.png', dpi=150)
    plt.close()


def save_model_comparison_chart(band_results):
    bands  = list(band_results.keys())
    models = ALL_MODELS
    x      = np.arange(len(bands))
    w      = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, mt in enumerate(models):
        accs = [band_results[b].get(mt, {}).get('test_acc', 0) for b in bands]
        bars = ax.bar(x + i * w, accs, w, label=mt.upper())
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x + w * (len(models)-1) / 2)
    ax.set_xticklabels([b.upper() for b in bands])
    ax.set_ylabel('Test Accuracy'); ax.set_ylim(0, 1.1)
    ax.set_title('All Models × All Bands'); ax.legend(); ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / 'model_comparison.png', dpi=150)
    plt.close()
    print("✅ Comparison chart saved")


# =============================================================================
# CELL 6 — MAIN LOOP
# =============================================================================
loader       = EEGDataLoader(DeviceType.EEGIS)
preprocessor = EEGPreprocessor(sampling_rate=128)
augmenter    = EEGAugmentation(sampling_rate=128)
channel_names = loader.channel_names
class_names   = list(loader.CLASS_NAMES.values())

band_results = {}   # band_results[band][model_type] = metrics dict
best_overall = {'test_acc': 0, 'band': None, 'model': None}

for band_idx, BAND in enumerate(ALL_BANDS, 1):
    print(f"\n{'='*70}")
    print(f"BAND {band_idx}/{len(ALL_BANDS)}: {BAND.upper()}")
    print('='*70)

    # 1. Load
    X, y = loader.load_eegis_dataset(DATASET_PATH, use_filtered_band=BAND)

    # 2. Preprocess (uses your full pipeline: bandpass + notch + zscore)
    X = preprocessor.preprocess(X)

    # 3. Split
    np.random.seed(SEED); torch.manual_seed(SEED)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=VAL_SPLIT/(1-TEST_SPLIT),
        stratify=y_tmp, random_state=SEED)

    print(f"Split → train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    # 4. Augment training set only
    if USE_AUG:
        X_train, y_train = augmenter.augment_all(
            X_train, y_train,
            augmentation_factor=2,
            snr_db=30.0,
            apply_sliding_window=True,
            apply_channel_flip=True
        )
        print(f"After aug: {len(X_train)} train samples")

    n_classes  = len(np.unique(y))
    n_channels = X.shape[1]
    n_samples  = X.shape[2]
    criterion  = torch.nn.CrossEntropyLoss()
    band_results[BAND] = {}
    best_band = {'val_acc': 0, 'model_type': None, 'model': None, 'test_acc': 0}

    # 5. Train every model, keep best
    for MODEL_TYPE in ALL_MODELS:
        result = train_one_model(
            MODEL_TYPE, n_classes,
            X_train, y_train, X_val, y_val,
            n_channels, n_samples
        )
        save_training_history(result['history'], BAND, MODEL_TYPE)

        # Evaluate on held-out test set
        test_ds = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
        test_metrics = validate(result['model'], test_ld, criterion)

        # Full metrics (accuracy, f1, kappa, …)
        all_preds = []
        result['model'].eval()
        with torch.no_grad():
            for X_b, _ in test_ld:
                out = result['model'](X_b.to(device))
                logits = out[0] if isinstance(out, tuple) else out
                all_preds.extend(logits.argmax(dim=1).cpu().numpy())

        full_metrics = compute_metrics(y_test, np.array(all_preds))
        save_confusion_matrix(y_test, np.array(all_preds), class_names, BAND, MODEL_TYPE)

        band_results[BAND][MODEL_TYPE] = {
            'best_val_acc': result['best_val_acc'],
            'test_acc':     full_metrics['accuracy'],
            'f1_score':     full_metrics['f1_score'],
            'kappa':        full_metrics['kappa'],
            'n_params':     result['n_params']
        }

        print(f"  📊 {MODEL_TYPE.upper()} → "
              f"val={result['best_val_acc']:.4f} | "
              f"test={full_metrics['accuracy']:.4f} | "
              f"f1={full_metrics['f1_score']:.4f} | "
              f"κ={full_metrics['kappa']:.4f}")

        # Save every model
        torch.save(result['model'].state_dict(),
                   OUTPUT_PATH / f'{MODEL_TYPE}_{BAND}.pt')
        with open(OUTPUT_PATH / f'history_{BAND}_{MODEL_TYPE}.json', 'w') as f:
            json.dump(result['history'], f)

        if result['best_val_acc'] > best_band['val_acc']:
            best_band = {
                'val_acc':    result['best_val_acc'],
                'test_acc':   full_metrics['accuracy'],
                'model_type': MODEL_TYPE,
                'model':      result['model']
            }

    # 6. Saliency with the winning model
    best_type  = best_band['model_type']
    best_model = best_band['model']
    print(f"\n  🏆 Best for {BAND.upper()}: {best_type.upper()} "
          f"(val={best_band['val_acc']:.4f} test={best_band['test_acc']:.4f})")

    all_saliency = np.zeros((n_classes, n_channels, n_samples))
    for class_id in range(n_classes):
        mask = y_test == class_id
        if mask.sum() == 0:
            continue
        try:
            sal = compute_saliency_map(best_model, X_test[mask][0], class_id)
            all_saliency[class_id] = sal
        except RuntimeError as e:
            print(f"  ⚠️  Saliency class {class_id}: {e}")

    save_channel_importance(channel_names, all_saliency.mean(axis=(0, 2)), BAND, best_type)

    if best_band['test_acc'] > best_overall['test_acc']:
        best_overall = {'test_acc': best_band['test_acc'],
                        'band': BAND, 'model': best_type}

# =============================================================================
# CELL 7 — FINAL REPORT
# =============================================================================
save_model_comparison_chart(band_results)

rows = [{'band': b, 'model': m, **v}
        for b, ms in band_results.items() for m, v in ms.items()]
summary_df = pd.DataFrame(rows).sort_values('test_acc', ascending=False)
print("\nFull results (sorted by test accuracy):")
print(summary_df.to_string(index=False))

summary_df.to_csv(OUTPUT_PATH / 'results.csv', index=False)
with open(OUTPUT_PATH / 'results.json', 'w') as f:
    results_json = {b: {m: {k: float(v) if k != 'n_params' else int(v)
                             for k, v in metrics.items()}
                        for m, metrics in ms.items()}
                    for b, ms in band_results.items()}
    json.dump(results_json, f, indent=2)

print(f"\n{'='*70}")
print(f"🏆 OVERALL BEST: {best_overall['model'].upper()} "
      f"on {best_overall['band'].upper()} — "
      f"Test Acc: {best_overall['test_acc']:.4f}")
print('='*70)