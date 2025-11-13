
# HW3 – Comparative Analysis of RNN Architectures for Sentiment Classification  
**Name:** Keshav Naram (121287748)  

---

## Overview
This project compares multiple RNN-based architectures (RNN, LSTM, BiLSTM) for sentiment classification using the IMDb Movie Review dataset.  
We analyze the effects of architecture type, activation function, optimizer, sequence length, and gradient clipping on accuracy, F1 score, and training time.

---

## Setup
### 1. Create Environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```


---

## Run Experiments

### Single Script for All Combinations

```bash
python run_all_experiments.py
```

This script automatically runs **all combinations** of:

* Architectures: RNN, LSTM, BiLSTM
* Activation functions: ReLU, Sigmoid, Tanh
* Optimizers: Adam, SGD, RMSProp
* Sequence lengths: 25, 50, 100
* Gradient clipping: True, False

It saves the results to:

```
results/metrics.csv
```


* Read results from `results/metrics.csv`
* Generates plots for:

  * Accuracy vs. Sequence Length
  * F1-score vs. Sequence Length
  * Training Loss vs. Epochs (for best and worst models)
* Save all plots under:

```
results/plots/
```
---

## Notes

* Dataset: IMDb Movie Reviews (50,000 reviews; 25k train / 25k test)
* Vocab: top 10,000 words
* Fixed embedding size: 100
* Hidden size: 64
* Dropout: 0.5
* Batch size: 32
* Loss: Binary cross-entropy
* Metric: Accuracy, F1-score

---

## Reproducibility

```python
import torch, random, numpy as np
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
```

## Output Example Format

| Model  | Activation | Optimizer | Seq Len | Grad Clip | Accuracy | F1   | Time (s) |
| ------ | ---------- | --------- | ------- | --------- | -------- | ---- | -------- |
| RNN    | ReLU       | Adam      | 50      | True      | 0.86     | 0.84 | 42.1     |
| LSTM   | Tanh       | RMSProp   | 100     | False     | 0.88     | 0.86 | 64.9     |
| BiLSTM | ReLU       | Adam      | 50      | True      | 0.89     | 0.87 | 55.3     |

---
## Dataset summary

run ```dataset_summary.py``` for getting summary of the dataset
## Files

```
src/
  preprocess.py
  models.py
  train.py
  utils.py
results/
  metrics.csv
  plots/
run_all_experiments.py
requirements.txt
README.md
```