# CodeAlpha_CreditScoringModel
# Handwritten Character Recognition
**Author:** KAVIN S
**Internship:** CodeAlpha Machine Learning Internship

## Overview
A PyTorch project that recognises handwritten digits and characters using CNNs, with CRNN + CTC for word-level recognition.

## Files
| File | Purpose |
|---|---|
| `model.py` | DigitCNN, CharacterCNN, CRNN |
| `train.py` | Training pipeline |
| `predict.py` | Inference on images |
| `requirements.txt` | Python dependencies |

## Setup
```bash
pip install -r requirements.txt
```

## Train
```bash
python train.py --dataset mnist --epochs 10
python train.py --dataset emnist --epochs 15
```

## Results
| Dataset | Accuracy |
|---|
| MNIST | ~99.4% |
| EMNIST-balanced | ~91% |

## Tech Stack
- Python, PyTorch, torchvision
- CNN, CRNN, CTC Loss
