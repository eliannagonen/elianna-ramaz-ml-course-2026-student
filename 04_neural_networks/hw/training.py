"""HW04 - Training utilities.

Implement the spec in spec.pdf. The public API of this file is:

    train_one_epoch(model, loader, criterion, optimizer, device)
    validate(model, loader, criterion, device)
    train(model, train_loader, val_loader, optimizer, criterion,
          max_epochs, patience, device, scheduler=None)

Run tests:   uv run pytest
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
) -> float:
    
    model.train()
    total_loss = 0
    example_count = 0

    for (x,y) in loader:
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        predictions = model(x)
        loss = criterion(predictions, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        example_count += x.size(0)

    return float(total_loss / example_count)

def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str,
) -> tuple[float, float]:

    model.eval()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for (x,y) in loader:
            x = x.to(device)
            y = y.to(device)

            predictions = model(x)
            loss = criterion(predictions, y)

            predicted_class = torch.argmax(predictions, dim=1)
            total_loss += (loss * y.shape[0]).item()
            total_correct += (predicted_class == y).sum().item()
            total_samples += y.shape[0]
    
    if total_samples == 0:
        return 0.0, 0.0
    
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return float(avg_loss), float(accuracy)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    max_epochs: int,
    patience: int,
    device: torch.device | str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict:
    """See spec.pdf."""
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "best_epoch": 0}
    best_loss = float("inf")
    saved = copy.deepcopy(model.state_dict())
    epochs_since_improvement = 0 

    for epoch in range(max_epochs):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        history['train_loss'].append(loss)

        avg_loss, accuracy = validate(model, val_loader, criterion, device)
        history['val_loss'].append(avg_loss)
        history['val_acc'].append(accuracy)

        if scheduler is not None:
            scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            saved = copy.deepcopy(model.state_dict())
            history['best_epoch'] = epoch
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= patience:
                break

    model.load_state_dict(saved)
    return history
        
        
