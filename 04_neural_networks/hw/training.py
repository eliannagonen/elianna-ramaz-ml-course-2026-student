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
    """See spec.pdf."""
    raise NotImplementedError("Implement validate()")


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
    raise NotImplementedError("Implement train()")
