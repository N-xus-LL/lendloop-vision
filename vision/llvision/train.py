import argparse
import math
import random
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import WEIGHTS, prepared_splits
from .model import METADATA, build_model, load_model, select_device

def _history_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(f"{checkpoint.stem}.history.json")


def _save_history(path: Path, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _new_history(
    *,
    mode: str,
    data: Path,
    checkpoint: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    learning_rates: dict[str, float],
    source_checkpoint: Path | None = None,
    unfreeze_last: int | None = None,
) -> dict:
    return {
        "format_version": 1,
        "mode": mode,
        "dataset": str(data),
        "checkpoint": str(checkpoint),
        "source_checkpoint": str(source_checkpoint) if source_checkpoint else None,
        "configuration": {
            "requested_epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "learning_rates": learning_rates,
            "unfreeze_last": unfreeze_last,
        },
        "best_epoch": None,
        "best_validation_accuracy": None,
        "epochs": [],
    }


def _record_epoch(
    history: dict,
    *,
    epoch: int,
    train_loss: float,
    train_accuracy: float,
    validation_loss: float,
    validation_accuracy: float,
) -> None:
    history["epochs"].append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "train_accuracy": float(train_accuracy),
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
    })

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
    history_path = _history_path(checkpoint)
    history = _new_history(
        mode="baseline",
        data=data,
        checkpoint=checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        learning_rates={"classifier": lr},
    )
    best = -1.0
    for epoch in range(1, epochs + 1):
        loss, accuracy = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, device)
        print(f"epoch={epoch} train_loss={loss:.5f} train_accuracy={accuracy:.4f} "
              f"val_loss={val_loss:.5f} val_accuracy={val_accuracy:.4f}")
        _record_epoch(
            history,
            epoch=epoch,
            train_loss=loss,
            train_accuracy=accuracy,
            validation_loss=val_loss,
            validation_accuracy=val_accuracy,
        )
        if val_accuracy > best:
            best = val_accuracy
            history["best_epoch"] = epoch
            history["best_validation_accuracy"] = float(val_accuracy)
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
        _save_history(history_path, history)

    print(f"Training history: {history_path}")


def fine_tune(data: Path, source_checkpoint: Path, checkpoint: Path,
              epochs=5, batch_size=16, classifier_lr=0.0001,
              backbone_lr=0.00001, unfreeze_last=2, seed=42, *, synthetic=False):
    if epochs < 1 or batch_size < 1 or not math.isfinite(classifier_lr) or classifier_lr <= 0:
        raise ValueError("Epochs, batch size and classifier learning rate must be positive")
    if not math.isfinite(backbone_lr) or backbone_lr <= 0:
        raise ValueError("Backbone learning rate must be positive")
    if unfreeze_last < 1:
        raise ValueError("unfreeze_last must be at least 1")
    if checkpoint.suffix not in {".pt", ".pth"}:
        raise ValueError("Choose a .pt or .pth checkpoint path")
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"Baseline checkpoint does not exist: {source_checkpoint}")
    if source_checkpoint.suffix not in {".pt", ".pth"}:
        raise ValueError("The source checkpoint must have a .pt or .pth extension")
    if source_checkpoint.resolve() == checkpoint.resolve():
        raise ValueError("Use a different output checkpoint so the baseline is preserved")

    random.seed(seed)
    torch.manual_seed(seed)
    training, validation = prepared_splits(data)
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=batch_size)
    device = torch.device("cpu") if synthetic else select_device()

    # load_model checks the architecture, ordered classes, preprocessing and weights.
    model = load_model(source_checkpoint, device, allow_synthetic=synthetic)
    feature_modules = list(model.features.children())
    if unfreeze_last > len(feature_modules):
        raise ValueError(
            f"unfreeze_last={unfreeze_last} exceeds the {len(feature_modules)} feature modules"
        )

    model.features.requires_grad_(False)
    for module in feature_modules[-unfreeze_last:]:
        module.requires_grad_(True)
    model.classifier.requires_grad_(True)

    backbone_parameters = [p for p in model.features.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam([
        {"params": model.classifier.parameters(), "lr": classifier_lr},
        {"params": backbone_parameters, "lr": backbone_lr},
    ])

    print(
        f"device={device} train={len(training)} validation={len(validation)} "
        f"fine_tune_from={source_checkpoint} unfreeze_last={unfreeze_last} "
        f"classifier_lr={classifier_lr:g} backbone_lr={backbone_lr:g}"
    )
    history_path = _history_path(checkpoint)
    history = _new_history(
        mode="fine_tuning",
        data=data,
        checkpoint=checkpoint,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        learning_rates={
            "classifier": classifier_lr,
            "backbone": backbone_lr,
        },
        source_checkpoint=source_checkpoint,
        unfreeze_last=unfreeze_last,
    )
    best = -1.0
    for epoch in range(1, epochs + 1):
        loss, accuracy = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, device)
        print(f"epoch={epoch} train_loss={loss:.5f} train_accuracy={accuracy:.4f} "
              f"val_loss={val_loss:.5f} val_accuracy={val_accuracy:.4f}")
        _record_epoch(
            history,
            epoch=epoch,
            train_loss=loss,
            train_accuracy=accuracy,
            validation_loss=val_loss,
            validation_accuracy=val_accuracy,
        )
        if val_accuracy > best:
            best = val_accuracy
            history["best_epoch"] = epoch
            history["best_validation_accuracy"] = float(val_accuracy)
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
                "lr": classifier_lr,
                "fine_tuned_from": str(source_checkpoint),
                "classifier_lr": classifier_lr,
                "backbone_lr": backbone_lr,
                "unfrozen_feature_modules": unfreeze_last,
            }, checkpoint)
            print(f"Saved {checkpoint}")
        _save_history(history_path, history)

    print(f"Fine-tuning history: {history_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune the LL-Vision classifier")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baseline.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fine-tune-from", type=Path)
    parser.add_argument("--unfreeze-last", type=int, default=2)
    parser.add_argument("--classifier-lr", type=float, default=0.0001)
    parser.add_argument("--backbone-lr", type=float, default=0.00001)
    args = parser.parse_args()

    if args.fine_tune_from is None:
        train(**{
            "data": args.data,
            "checkpoint": args.checkpoint,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
        })
    else:
        fine_tune(
            data=args.data,
            source_checkpoint=args.fine_tune_from,
            checkpoint=args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            classifier_lr=args.classifier_lr,
            backbone_lr=args.backbone_lr,
            unfreeze_last=args.unfreeze_last,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
