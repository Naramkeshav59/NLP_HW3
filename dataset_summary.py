# dataset_summary.py

import pandas as pd
from src.preprocess import load_imdb_csv

def compute_dataset_summary(csv_path="data/IMDB Dataset.csv", max_vocab_size=10000, seq_len=50):
    """
    Computes dataset statistics: number of samples, average review length, vocab size.
    """
    # Load raw CSV
    df = pd.read_csv(csv_path)
    print(f"Total samples: {len(df)}")
    
    # Average review length (in words)
    df['review_length'] = df['review'].apply(lambda x: len(str(x).split()))
    avg_length = df['review_length'].mean()
    print(f"Average review length (words): {avg_length:.2f}")
    
    # Preprocess to get vocab size
    (_, _), (_, _), vocab_size = load_imdb_csv(csv_path, seq_len=seq_len, max_vocab_size=max_vocab_size)
    print(f"Vocabulary size (after preprocessing, max {max_vocab_size}): {vocab_size}")
    
    # Class distribution
    label_counts = df['sentiment'].value_counts()
    print("\nClass distribution:")
    print(label_counts)
    
    # Return summary as dict
    summary = {
        "total_samples": len(df),
        "avg_review_length": avg_length,
        "vocab_size": vocab_size,
        "label_counts": label_counts.to_dict()
    }
    return summary

if __name__ == "__main__":
    summary = compute_dataset_summary()
