# Kaggle Setup Guide for EEGIS EEG-BCI Model

This guide explains how to run your imagined speech decoder model on Kaggle with the EEGIS dataset.

## Quick Start

### Step 1: Create a Kaggle Notebook
1. Go to [Kaggle.com](https://www.kaggle.com)
2. Click **+ New** → **Notebook**
3. Give it a name like "EEGIS Training"

### Step 2: Add the EEGIS Dataset
1. In your notebook, click **+ Add Input**
2. Search for "EEGIS Dataset" or "olatayolateef"
3. Click **Add** to attach it to your notebook
   - Dataset path will be: `/kaggle/input/datasets/olatayolateef/eegis-dataset/EEGIS`

### Step 3: Add the Training Script
1. Copy the entire content of `kaggle_notebook.py` 
2. Paste it as the **first code cell** in your Kaggle notebook
3. Run the cell

## Dataset Structure

Your dataset in Kaggle should be organized like this:
```
/kaggle/input/datasets/olatayolateef/eegis-dataset/EEGIS/
├── Raw_Data/
│   ├── class_0/
│   │   ├── sample_1.csv
│   │   ├── sample_2.csv
│   │   └── ...
│   ├── class_1/
│   ├── class_2/
│   └── ...
├── Alpha_Filtered/
│   ├── class_0/
│   ├── class_1/
│   └── ...
├── Beta_Filtered/
├── Delta_Filtered/
├── Gamma_Filtered/
└── Theta_Filtered/
```

## Configuration Options

Edit these variables at the top of the script to customize your training:

```python
# Model parameters
MODEL_TYPE = 'hybrid'  # 'hybrid' or 'simple' (in Kaggle version)
BAND = 'alpha'         # 'raw', 'delta', 'theta', 'alpha', 'beta', 'gamma'

# Training parameters
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
DROPOUT = 0.3
```

## Available Frequency Bands

- **raw**: Raw EEG data without filtering
- **delta**: Delta band (0.5-4 Hz)
- **theta**: Theta band (4-8 Hz)
- **alpha**: Alpha band (8-12 Hz) - recommended
- **beta**: Beta band (12-30 Hz)
- **gamma**: Gamma band (30-40 Hz)

## Model Types

In the Kaggle version, two models are available:

1. **SimpleEEGNet** (recommended)
   - Lightweight CNN with 2 convolutional layers
   - Fast training
   - Good baseline performance

2. **HybridCNNRNN** 
   - Combines CNN + LSTM
   - Better feature learning
   - Longer training time

## Output Files

The script saves the following to `/kaggle/output/`:

- `{MODEL_TYPE}_model_{BAND}.pt` - Trained model weights
- `training_history_{BAND}.json` - Training metrics (loss, accuracy)
- `training_summary_{BAND}.txt` - Summary of training run

These files are downloadable from your Kaggle notebook.

## Troubleshooting

### Issue: Dataset not found
**Solution**: Make sure you've added the EEGIS dataset to your notebook under "Add Input"

### Issue: GPU memory error
**Solution**: Reduce `BATCH_SIZE` (e.g., from 32 to 16)

### Issue: Training is slow
**Solution**: 
- Reduce `EPOCHS` (e.g., from 50 to 20)
- Use `MODEL_TYPE = 'simple'`
- Use a different frequency band that loads faster

### Issue: Classes not found
**Solution**: Check that your dataset has the correct folder structure with `class_0` through `class_8` folders

## Running on Your Local Machine

To run the same training locally with your project:

```bash
python scripts/train.py \
    --data_path /path/to/eegis \
    --epochs 50 \
    --model_type hybrid \
    --band alpha \
    --batch_size 32
```

## Using Multiple Bands

To train on all bands and compare:

```python
# Modify the script to loop through bands:
for band in ['raw', 'delta', 'theta', 'alpha', 'beta', 'gamma']:
    BAND = band
    # ... run training
```

## Dataset Information

- **Source**: EEGIS Dataset (Mendeley Data)
- **Classes**: 9 communication intents
  - 0: Rest/Idle
  - 1: Ayuda (Help)
  - 2: Baño (Bath)
  - 3: Dolor (Pain)
  - 4: Gracias (Thank you)
  - 5: Hambre (Hunger)
  - 6: No
  - 7: Sed (Thirst)
  - 8: Sí (Yes)
- **Channels**: 14 (standard 10-20 EEG placement)
- **Sampling Rate**: 128 Hz
- **Sample Duration**: 1 second (128 time points)

## Hardware Requirements

- **GPU**: Kaggle provides free GPU (NVIDIA P100)
- **Memory**: ~4GB RAM needed for full dataset
- **Time**: ~5-10 minutes per epoch (depends on dataset size and GPU)

## Next Steps

After training:
1. Download your trained model
2. Use it for inference on new data
3. Integrate it into your full system
4. Experiment with different frequency bands and models

## Support

For issues with your code structure, refer to files in your local repository:
- Data loading: `core/data_loader.py`
- Preprocessing: `core/preprocessing.py`
- Models: `models/`
- Full training script: `scripts/train.py`
