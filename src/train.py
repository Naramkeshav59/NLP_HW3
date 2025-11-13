import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score
import time

def train_model(model, train_loader, val_loader, optimizer_name="adam", grad_clip=False, device="cpu", epochs=3):
    """Train model on GPU/CPU with optional gradient clipping and return avg epoch time and per-epoch losses."""

    criterion = nn.BCELoss()

    # Optimizer selection
    if optimizer_name.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
    elif optimizer_name.lower() == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=1e-3)
    else:
        optimizer = optim.SGD(model.parameters(), lr=1e-3)

    model.to(device)
    model.train()

    epoch_times = []
    epoch_losses = []

    for epoch in range(epochs):
        start_epoch = time.time()
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device, dtype=torch.float)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)
        epoch_times.append(time.time() - start_epoch)

    avg_epoch_time = sum(epoch_times) / epochs

    # Evaluate on validation/test set
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device, dtype=torch.float)
            preds = (model(inputs) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)

    # Free GPU memory
    torch.cuda.empty_cache()

    return acc, f1, avg_epoch_time, epoch_losses
