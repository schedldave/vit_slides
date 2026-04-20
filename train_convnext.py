"""
Simplified ConvNeXt training script for image classification
on the Fruits-360 (100x100) dataset.

Implements key ideas from "A ConvNet for the 2020s" (Liu et al., 2022):
  - Depthwise separable convolutions with large 7x7 kernels
  - Inverted bottleneck (expand then shrink channels)
  - LayerNorm instead of BatchNorm
  - GELU activation, fewer activation/normalisation layers
  - Patchify stem (non-overlapping strided convolution)

All core classes and evaluation helpers are importable without side-effects.

Usage:
    python train_convnext.py --epochs 30
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Class grouping: merge multiple Fruits-360 folders into one superclass
# ---------------------------------------------------------------------------

CLASS_GROUPS: dict[str, list[str]] = {
    "Apple": ["Apple Braeburn 1", "Apple Golden 1", "Apple Granny Smith 1",
              "Apple Pink Lady 1", "Apple Red Delicious 1"],
    "Banana": ["Banana 1", "Banana 3", "Banana 4",
               "Banana Lady Finger 1", "Banana Red 1"],
    "Cherry": ["Cherry 1", "Cherry Rainier 1", "Cherry Sour 1",
               "Cherry Wax Black 1", "Cherry Wax Yellow 1"],
    "Cucumber": ["Cucumber 1", "Cucumber 3", "Cucumber 5",
                 "Cucumber 7", "Cucumber 9"],
    "Grape": ["Grape 1", "Grape Blue 1", "Grape Pink 1",
              "Grape White 1", "Grape White 2"],
    "Peach": ["Peach 1", "Peach 2", "Peach 3",
              "Peach 5", "Peach Flat 1"],
    "Pear": ["Pear Abate 1", "Pear Forelle 1", "Pear Kaiser 1",
             "Pear Red 1", "Pear Williams 1"],
    "Pepper": ["Pepper 1", "Pepper Green 1", "Pepper Orange 1",
               "Pepper Red 1", "Pepper Yellow 1"],
    "Plum": ["Plum 1", "Plum 2", "Plum 3", "Plum 4", "Plum 5"],
    "Tomato": ["Tomato 1", "Tomato Cherry Red 1", "Tomato Heart 1",
               "Tomato Maroon 1", "Tomato Yellow 1"],
}


# ---------------------------------------------------------------------------
# 1. ConvNeXt components
# ---------------------------------------------------------------------------

class ConvNeXtBlock(nn.Module):
    """
    A single ConvNeXt block following the inverted bottleneck design.

    Architecture:
        Depthwise Conv 7x7 -> LayerNorm -> Pointwise Conv (expand 4x)
        -> GELU -> Pointwise Conv (shrink) -> residual
    """

    def __init__(self, dim: int, expansion: int = 4,
                 drop_path: float = 0.0):
        super().__init__()
        hidden_dim = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3,
                                groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
        return x + residual


class Downsample(nn.Module):
    """Spatial downsampling via LayerNorm + strided convolution."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return self.conv(x)


class SimpleConvNeXt(nn.Module):
    """
    Simplified ConvNeXt for classification.

    Architecture:
        Patchify stem (strided conv) -> stages of ConvNeXtBlocks
        with downsampling between stages -> global avg pool
        -> LayerNorm -> linear classifier
    """

    def __init__(self, img_size: int = 100, in_channels: int = 3,
                 num_classes: int = 10,
                 dims: tuple = (48, 96, 192),
                 depths: tuple = (2, 2, 2),
                 stem_patch: int = 4):
        super().__init__()
        self.dims = dims

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=stem_patch,
                      stride=stem_patch),
            nn.LayerNorm([dims[0],
                          img_size // stem_patch,
                          img_size // stem_patch]),
        )

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i, (dim, depth) in enumerate(zip(dims, depths)):
            stage = nn.Sequential(
                *[ConvNeXtBlock(dim) for _ in range(depth)]
            )
            self.stages.append(stage)
            if i < len(dims) - 1:
                self.downsamples.append(Downsample(dim, dims[i + 1]))

        self.head_norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the global-average-pooled feature vector."""
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        x = x.mean([-2, -1])  # global average pooling
        x = self.head_norm(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.head(features)


# ---------------------------------------------------------------------------
# 2. Dataset handling
# ---------------------------------------------------------------------------

def clone_fruits360(data_dir: str) -> None:
    """Clone the Fruits-360 100x100 dataset if it does not already exist."""
    repo_url = "https://github.com/fruits-360/fruits-360-100x100.git"
    dest = Path(data_dir)
    if dest.exists() and any(dest.iterdir()):
        print(f"[data] {dest} already exists – skipping clone.")
        return
    print(f"[data] Cloning Fruits-360 into {dest} …")
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(dest)],
        check=True,
    )
    print("[data] Clone complete.")


def _filter_to_classes(
    dataset: datasets.ImageFolder,
    class_names: list[str],
) -> datasets.ImageFolder:
    """Filter an ImageFolder in-place to keep only *class_names*."""
    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    old_to_new = {}
    for old_idx, old_name in enumerate(dataset.classes):
        if old_name in name_to_idx:
            old_to_new[old_idx] = name_to_idx[old_name]

    filtered_samples = [
        (path, old_to_new[label])
        for path, label in dataset.samples
        if label in old_to_new
    ]
    dataset.samples = filtered_samples
    dataset.targets = [s[1] for s in filtered_samples]
    dataset.imgs = filtered_samples
    dataset.classes = class_names
    dataset.class_to_idx = name_to_idx
    return dataset


def _group_by_mapping(
    dataset: datasets.ImageFolder,
    class_groups: dict[str, list[str]],
) -> datasets.ImageFolder:
    """Remap an ImageFolder so multiple folders map to one grouped class."""
    group_names = sorted(class_groups.keys())
    folder_to_group: dict[str, int] = {}
    for group_idx, name in enumerate(group_names):
        for folder in class_groups[name]:
            folder_to_group[folder] = group_idx

    old_idx_to_new: dict[int, int] = {}
    for old_idx, old_name in enumerate(dataset.classes):
        if old_name in folder_to_group:
            old_idx_to_new[old_idx] = folder_to_group[old_name]

    filtered = [
        (path, old_idx_to_new[label])
        for path, label in dataset.samples
        if label in old_idx_to_new
    ]
    dataset.samples = filtered
    dataset.targets = [s[1] for s in filtered]
    dataset.imgs = filtered
    dataset.classes = group_names
    dataset.class_to_idx = {n: i for i, n in enumerate(group_names)}
    return dataset


def get_train_transform(img_size: int = 100) -> transforms.Compose:
    """Training augmentation pipeline for classification."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.3, hue=0.1,
            ),
        ], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform(img_size: int = 100) -> transforms.Compose:
    """Deterministic transform used during evaluation."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def build_dataloaders(
    data_dir: str,
    batch_size: int = 128,
    img_size: int = 100,
    num_workers: int = 4,
    subset_classes: list[str] | None = None,
    class_groups: dict[str, list[str]] | None = None,
) -> Tuple[DataLoader, DataLoader, list[str]]:
    """Build training and test dataloaders for classification."""
    train_path = os.path.join(data_dir, "Training")
    test_path = os.path.join(data_dir, "Test")

    train_tf = get_train_transform(img_size)
    eval_tf = get_eval_transform(img_size)

    train_ds = datasets.ImageFolder(train_path, transform=train_tf)
    test_ds = datasets.ImageFolder(test_path, transform=eval_tf)

    if class_groups is not None:
        train_ds = _group_by_mapping(train_ds, class_groups)
        test_ds = _group_by_mapping(test_ds, class_groups)
        n_folders = sum(len(v) for v in class_groups.values())
        print(f"[data] Grouped {n_folders} folders into "
              f"{len(class_groups)} classes: {sorted(class_groups.keys())}")
    elif subset_classes is not None:
        train_ds = _filter_to_classes(train_ds, subset_classes)
        test_ds = _filter_to_classes(test_ds, subset_classes)
        print(f"[data] Using subset of {len(subset_classes)} classes: "
              f"{subset_classes}")

    class_names = train_ds.classes

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"[data] Train: {len(train_ds)} images, "
          f"Test: {len(test_ds)} images, "
          f"Classes: {len(class_names)}")

    return train_loader, test_loader, class_names


# ---------------------------------------------------------------------------
# 3. Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: SimpleConvNeXt,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{running_loss / total:.4f}",
                         acc=f"{correct / total:.2%}")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: SimpleConvNeXt,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def train(args: argparse.Namespace) -> None:
    device = _get_device()
    print(f"[train] Using device: {device}")

    clone_fruits360(args.data_dir)

    groups = CLASS_GROUPS if args.use_groups else None
    subset = args.subset_classes if (not args.use_groups and args.subset_classes) else None
    train_loader, test_loader, class_names = build_dataloaders(
        args.data_dir, args.batch_size, img_size=100,
        num_workers=args.num_workers, subset_classes=subset,
        class_groups=groups,
    )

    num_classes = len(class_names)
    dims = tuple(int(d) for d in args.dims.split(","))
    depths = tuple(int(d) for d in args.depths.split(","))

    model = SimpleConvNeXt(
        img_size=100,
        num_classes=num_classes,
        dims=dims,
        depths=depths,
        stem_patch=args.stem_patch,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "train_acc": [],
               "test_loss": [], "test_acc": []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.2%}  "
              f"test_loss={test_loss:.4f}  test_acc={test_acc:.2%}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if epoch % args.save_every == 0:
            path = ckpt_dir / f"convnext_cls_ep{epoch}.pth"
            torch.save(model.state_dict(), path)
            print(f"  -> checkpoint saved to {path}")

    final_path = ckpt_dir / "convnext_cls_final.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "history": history,
        "epoch": args.epochs,
        "class_names": class_names,
        "config": {
            "img_size": 100,
            "num_classes": num_classes,
            "dims": dims,
            "depths": depths,
            "stem_patch": args.stem_patch,
        },
    }, final_path)
    print(f"[train] Final model saved to {final_path}")
    print(f"[train] Best test accuracy: {max(history['test_acc']):.2%}")


# ---------------------------------------------------------------------------
# 4. Evaluation helpers (importable)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model: SimpleConvNeXt,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract global-avg-pooled features for every sample."""
    model.eval()
    all_features: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels in tqdm(dataloader, desc="Extracting features",
                               leave=False):
        images = images.to(device, non_blocking=True)
        features = model.forward_features(images)
        all_features.append(features.cpu())
        all_labels.append(labels)

    return (
        torch.cat(all_features).numpy(),
        torch.cat(all_labels).numpy(),
    )


@torch.no_grad()
def get_feature_maps(
    model: SimpleConvNeXt,
    image: torch.Tensor,
    device: torch.device,
) -> list[torch.Tensor]:
    """Return intermediate feature maps from each stage."""
    model.eval()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)

    maps = []
    x = model.stem(image)
    for i, stage in enumerate(model.stages):
        x = stage(x)
        maps.append(x.cpu())
        if i < len(model.downsamples):
            x = model.downsamples[i](x)
    return maps


# ---------------------------------------------------------------------------
# 5. Utilities
# ---------------------------------------------------------------------------

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a simplified ConvNeXt for classification "
                    "on Fruits-360 (100x100).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)

    parser.add_argument("--dims", type=str, default="48,96,192",
                        help="Channel dimensions per stage (comma-separated)")
    parser.add_argument("--depths", type=str, default="2,2,2",
                        help="Number of blocks per stage (comma-separated)")
    parser.add_argument("--stem-patch", type=int, default=4)

    parser.add_argument(
        "--use-groups", action="store_true", default=True,
        help="Merge folders into 10 fruit superclasses (default: True)",
    )
    parser.add_argument(
        "--no-groups", dest="use_groups", action="store_false",
        help="Disable folder grouping, use raw class folders",
    )
    parser.add_argument(
        "--subset-classes", type=str, nargs="+", default=None,
        help="Limit training to these class names (only with --no-groups)",
    )

    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train(parse_args())
