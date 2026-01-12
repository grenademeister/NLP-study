# Minimal Neural Network Pipeline Template

This repository reproduces the mainline modular addition experiment from
"Progress Measures for Grokking via Mechanistic Interpretability" (ICLR 2023).
It includes a 1-layer transformer, full-batch training, and scripts to generate
the main paper figures.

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
python figures.py -c config.yaml
```

## Outputs

- Training logs and checkpoints: `var/logs`, `var/checkpoints`
- Metrics: `var/metrics`
- Figures: `figures/figure2.png` through `figures/figure7.png`
