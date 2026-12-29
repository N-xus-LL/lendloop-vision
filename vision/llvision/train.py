import argparse
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import WEIGHTS, prepared_splits
from .model import METADATA, build_model, select_device


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    model.features.eval()  # Frozen BatchNorm must keep its running statistics.
    criterion = nn.CrossEntropyLoss()
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss. Check the images and learning rate.")
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / count, correct / count


def train(data: Path, checkpoint: Path, epochs=5, batch_size=16, lr=0.001,
          seed=42, *, synthetic=False):
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    if checkpoint.suffix not in {".pt", ".pth"}:
        raise ValueError("Choose a .pt or .pth checkpoint path")
    random.seed(seed)
    torch.manual_seed(seed)
    training, validation = prepared_splits(data)
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=batch_size)
    device = torch.device("cpu") if synthetic else select_device()
    print(f"device={device} train={len(training)} validation={len(validation)} synthetic={synthetic}")
    model = build_model(pretrained=not synthetic).to(device)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)
    best = -1.0
    for epoch in range(1, epochs + 1):
        loss, accuracy = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, device)
        print(f"epoch={epoch} train_loss={loss:.5f} train_accuracy={accuracy:.4f} "
              f"val_loss={val_loss:.5f} val_accuracy={val_accuracy:.4f}")
        if val_accuracy > best:
            best = val_accuracy
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                **METADATA,
                "weights": None if synthetic else WEIGHTS.name,
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "seed": seed,
                "batch_size": batch_size,
                "lr": lr,
            }, checkpoint)
            print(f"Saved {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description="Train the LL-Vision baseline")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baseline.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
