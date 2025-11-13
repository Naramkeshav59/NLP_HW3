from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import os
import torch

def create_dataloader(x, y, batch_size=32):
    """
    Creates a PyTorch DataLoader from input features and labels.

    Args:
        x           : input sequences (numpy array or tensor)
        y           : labels (numpy array or tensor)
        batch_size  : batch size for DataLoader

    Returns:
        DataLoader  : shuffled DataLoader for training/validation
    """
    dataset = TensorDataset(torch.tensor(x, dtype=torch.long),
                            torch.tensor(y, dtype=torch.float))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def save_metrics(result_dict, filepath="results/metrics.csv"):
    """
    Appends a single experiment's metrics to a CSV file.

    Args:
        result_dict : dictionary containing metrics (Accuracy, F1, Time, etc.)
        filepath    : path to save CSV
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame([result_dict])
    if os.path.exists(filepath):
        df.to_csv(filepath, mode='a', header=False, index=False)
    else:
        df.to_csv(filepath, index=False)
