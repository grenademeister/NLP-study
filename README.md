# Minimal Neural Network Pipeline Template

This repository provides a bare-bones PyTorch training pipeline with a synthetic
dataset and a simple MLP. Replace the dataset and model with your own code.

## Requirements

- Python 3.11+
- uv

## Project Structure

```
config.yaml   # Training configuration
dataset.py    # Synthetic Dataset template
model.py      # Simple MLP template
train.py      # Training loop with logging, scheduler, early stopping
callback.py   # Generic callbacks (early stopping, checkpointing)
```

## Quick Start

```bash
uv sync
python train.py -c config.yaml
```

## Replace with Real Code

- Swap `SyntheticDataset` in `dataset.py` with your real dataset.
- Replace `SimpleMLP` in `model.py` with your model.
- Update `config.yaml` for data, model parameters, and training settings.
