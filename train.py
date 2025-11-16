# Purpose:
# - Build a small ResNet-18 that works on 32x32 CIFAR-like images.
# - Train it with our DataLoaders (from dataloaders.py).
# - Save the best checkpoint by validation accuracy.
# - Include a quick “smoke test” mode using --limit-steps to run just a few batches.

import os
import argparse

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from torchvision import models

# We import our loaders from the separate file you already have.
# This keeps cleaning/loading separate from training.
from dataloaders import get_loaders

# Pick device: GPU if available, else CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resnet18_cifar(num_classes: int) -> nn.Module:
    """
    What this does:
    - Start with torchvision's ResNet-18 (a standard image model).
    - Change the first conv to 3x3 stride=1 and remove the first maxpool.
      This makes it work well on small 32x32 images.
    - Replace the final FC layer to match our number of classes (10 for CIFAR-10).
    """
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def count_parameters(model: nn.Module) -> int:
    """
    Count how many trainable parameters the model has.
    Useful to know model size/complexity.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute simple top-1 accuracy:
    - Pick largest logit as the predicted class for each item.
    - Compare to the true labels and average.
    """
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct / total


def run_epoch(model,
              loader,
              optimizer=None,
              loss_fn=None,
              train=True,
              limit_steps=0) -> tuple[float, float]:
    """
    Run one epoch.
    - If train=True, we do forward + backward + step.
    - If train=False, we only do forward and compute metrics.
    - limit_steps lets us stop early after a small number of batches
      (this is handy for a quick “smoke test”).
    Returns: (average_loss, average_accuracy)
    """
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0
    steps = 0

    # Turn grads on/off depending on train/eval.
    torch.set_grad_enabled(train)

    for xb, yb in loader:
        steps += 1
        if limit_steps and steps > limit_steps:
            break

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        if train:
            optimizer.zero_grad()

        logits = model(xb)
        loss = loss_fn(logits, yb) if loss_fn is not None else torch.tensor(0.0, device=xb.device)

        if train:
            loss.backward()
            optimizer.step()

        # Track running totals for mean loss/acc.
        bs = yb.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy_from_logits(logits, yb) * bs
        total_samples += bs

    # Avoid division by zero if no samples
    avg_loss = (total_loss / total_samples) if total_samples else 0.0
    avg_acc  = (total_acc  / total_samples) if total_samples else 0.0
    return avg_loss, avg_acc


def main():
    """
    What this does:
    - Parse a few simple command-line options.
    - Build train/val loaders from your cleaned CSVs.
    - Build the model, optimizer, and LR scheduler.
    - Run training for N epochs (or a tiny smoke test if you set --limit-steps).
    - Save the best checkpoint by validation accuracy (unless you pass --no-save).
    """
    ap = argparse.ArgumentParser()
    # Basic training options
    ap.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    ap.add_argument("--limit-steps", type=int, default=0, help="Max batches per epoch (0 = full epoch)")
    ap.add_argument("--no-save", action="store_true", help="Do not save the best checkpoint")
    ap.add_argument("--batch-train", type=int, default=128, help="Train batch size")
    ap.add_argument("--batch-val", type=int, default=256, help="Val batch size")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    ap.add_argument("--pin-memory", type=int, default=1, help="Pin memory (1) or not (0)")

    # Paths (defaults assume you ran the cleaner and split scripts)
    ap.add_argument("--img-root", default="data/clean/train", help="Folder with cleaned train images")
    ap.add_argument("--train-csv", default="data/reports/train_split_clean.csv", help="CSV for train split")
    ap.add_argument("--val-csv",   default="data/reports/val_split_clean.csv",   help="CSV for val split")

    args = ap.parse_args()

    # Build data loaders (these also return the mapping label->index so it's stable)
    train_loader, val_loader, class_to_idx = get_loaders(
        img_root=args.img_root,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        batch_train=args.batch_train,
        batch_val=args.batch_val,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
    )
    num_classes = len(class_to_idx)

    # Peek at one batch shape so we "prove" resolution is [B, 3, 32, 32]
    xb, yb = next(iter(train_loader))
    print(f"Batch shapes: inputs={tuple(xb.shape)}, labels={tuple(yb.shape)}")

    # Build the model
    model = resnet18_cifar(num_classes=num_classes).to(DEVICE)
    print(f"Trainable params: {count_parameters(model)/1e6:.2f} M")

    # Standard loss for multi-class classification
    loss_fn = nn.CrossEntropyLoss()

    # Optimizer: SGD with momentum is a good, simple baseline
    optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

    # Scheduler: step down LR at a few milestones (you can keep these for 200 epochs)
    scheduler = MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)

    # Train loop
    epochs = args.epochs
    best_val_acc = 0.0
    ckpt_path = "checkpoints/best.ckpt"
    os.makedirs("checkpoints", exist_ok=True)

    # If you use --limit-steps to a small number, it's a quick smoke test.
    if args.limit_steps:
        print(f"SMOKE TEST MODE: epochs={epochs}, limit-steps={args.limit_steps}, no-save={args.no_save}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(
            model, train_loader, optimizer=optimizer, loss_fn=loss_fn,
            train=True, limit_steps=args.limit_steps
        )
        va_loss, va_acc = run_epoch(
            model, val_loader, optimizer=None, loss_fn=loss_fn,
            train=False, limit_steps=args.limit_steps
        )
        scheduler.step()

        # Print progress every 10 epochs and also at epoch 1
        if epoch % 10 == 0 or epoch == 1 or args.limit_steps:
            print(f"Epoch {epoch:03d} | train_loss {tr_loss:.4f} acc {tr_acc:.4f} | val_loss {va_loss:.4f} acc {va_acc:.4f}")

        # Save best model by validation accuracy (unless --no-save)
        if (va_acc > best_val_acc) and (not args.no_save):
            best_val_acc = va_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                ckpt_path
            )

    print(f"Done. Best val acc: {best_val_acc:.4f}")
    if not args.no_save:
        print(f"Best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()