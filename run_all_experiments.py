import time
import os
import pandas as pd
import torch
import matplotlib.pyplot as plt
from src.preprocess import load_imdb_csv
from src.models import SentimentRNN
from src.train import train_model
from src.utils import create_dataloader

# -------------------------------
# 1. Setup
# -------------------------------
os.makedirs("results", exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

csv_path = "data/IMDB Dataset.csv"
vocab_size = 10000
batch_size = 32
epochs = 3  

# -------------------------------
# 2. Define experiments (30 runs)
# -------------------------------
experiments = [
    ("RNN", "relu", "adam", 25, True),
    ("RNN", "relu", "adam", 50, True),
    ("RNN", "relu", "adam", 100, True),
    ("RNN", "relu", "sgd", 25, False),
    ("RNN", "tanh", "sgd", 50, True),
    ("RNN", "tanh", "rmsprop", 50, False),
    ("RNN", "sigmoid", "adam", 25, True),
    ("LSTM", "relu", "adam", 25, True),
    ("LSTM", "relu", "adam", 50, False),
    ("LSTM", "relu", "sgd", 50, True),
    ("LSTM", "tanh", "adam", 50, True),
    ("LSTM", "tanh", "rmsprop", 100, False),
    ("LSTM", "sigmoid", "adam", 50, True),
    ("LSTM", "sigmoid", "sgd", 25, False),
    ("BiLSTM", "relu", "adam", 25, True),
    ("BiLSTM", "relu", "rmsprop", 50, True),
    ("BiLSTM", "tanh", "adam", 50, False),
    ("BiLSTM", "tanh", "sgd", 100, True),
    ("BiLSTM", "sigmoid", "adam", 50, True),
    ("BiLSTM", "sigmoid", "rmsprop", 25, False),
    ("RNN", "tanh", "adam", 100, True),
    ("RNN", "sigmoid", "sgd", 50, True),
    ("LSTM", "relu", "rmsprop", 25, False),
    ("LSTM", "tanh", "sgd", 50, True),
    ("BiLSTM", "relu", "sgd", 50, True),
    ("BiLSTM", "tanh", "rmsprop", 25, False),
    ("BiLSTM", "sigmoid", "adam", 100, True),
    ("RNN", "relu", "rmsprop", 50, False),
    ("LSTM", "sigmoid", "rmsprop", 25, True),
    ("BiLSTM", "relu", "adam", 100, False),
]

results = []
losses_dict = {}

# -------------------------------
# 3. Run experiments
# -------------------------------
for i, (arch, activation, optimizer, seq_len, grad_clip) in enumerate(experiments, 1):
    print(f"[{i}/{len(experiments)}] Running: {arch}-{activation}-{optimizer}-Seq{seq_len}-GradClip{grad_clip}")
    start_time = time.time()

    # Load and preprocess data
    (x_train, y_train), (x_test, y_test), _ = load_imdb_csv(csv_path, seq_len=seq_len, max_vocab_size=vocab_size)
    train_loader = create_dataloader(x_train, y_train, batch_size=batch_size)
    test_loader = create_dataloader(x_test, y_test, batch_size=batch_size)

    # Initialize model
    model = SentimentRNN(
        vocab_size=vocab_size,
        embedding_dim=100,
        hidden_size=64,
        model_type=arch,
        activation=activation,
        dropout=0.5,
        num_layers=2
    )

    # Train model and collect per-epoch losses
    acc, f1, avg_epoch_time, epoch_losses = train_model(
        model, train_loader, test_loader,
        optimizer_name=optimizer,
        grad_clip=grad_clip,
        device=device,
        epochs=epochs
    )

    # Save results
    results.append([arch, activation, optimizer, seq_len, grad_clip, acc, f1, avg_epoch_time])
    losses_dict[f"{arch}-{activation}-{optimizer}-Seq{seq_len}-GradClip{grad_clip}"] = epoch_losses

    print(f"Result -> Acc: {acc:.4f}, F1: {f1:.4f}, Avg Epoch Time: {avg_epoch_time:.1f}s\n")

# -------------------------------
# 4. Save metrics CSV
# -------------------------------
df = pd.DataFrame(results, columns=["Architecture","Activation","Optimizer","Seq_Len","Grad_Clip","Accuracy","F1","Avg_Epoch_Time_s"])
df.to_csv("results/metrics.csv", index=False)

# -------------------------------
# 5. Generate Plots
# -------------------------------
os.makedirs("results/plots", exist_ok=True)

# Accuracy/F1 vs Sequence Length
grouped = df.groupby("Seq_Len")[["Accuracy","F1"]].mean()
ax = grouped.plot(marker='o', title="Accuracy/F1 vs Sequence Length")
ax.set_ylabel("Score")
plt.savefig("results/plots/performance_vs_length.png")
plt.close()

# Training loss vs epochs (best and worst models)
best_idx = df["F1"].idxmax()
worst_idx = df["F1"].idxmin()

for idx, label in zip([best_idx, worst_idx], ["best_model", "worst_model"]):
    key = f"{df.loc[idx,'Architecture']}-{df.loc[idx,'Activation']}-{df.loc[idx,'Optimizer']}-Seq{df.loc[idx,'Seq_Len']}-GradClip{df.loc[idx,'Grad_Clip']}"
    plt.plot(losses_dict[key], marker='o')
    plt.title(f"Training Loss vs Epochs ({label})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(f"results/plots/training_loss_{label}.png")
    plt.close()

print("All experiments completed. Metrics and plots saved in results/")
