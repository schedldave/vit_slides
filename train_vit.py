"""
Vision Transformer (ViT) training script with SimCLR-style contrastive learning
on the Fruits-360 (100x100) dataset.

All core classes and evaluation helpers are importable without side-effects.

Usage:
    python train_vit.py --epochs 50
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm


# ---------------------------------------------------------------------------
# 1. Vision Transformer components
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and linearly embed them."""

    def __init__(self, img_size: int = 100, patch_size: int = 10,
                 in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, embed_dim, H', W') -> (B, num_patches, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with scaled dot-product."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out, attn


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: LN -> MSA -> residual -> LN -> MLP -> residual."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8,
                 mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads,
                                           attn_drop=drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(x_norm)
        x = residual + attn_out

        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class VisionTransformer(nn.Module):
    """
    Full Vision Transformer with a contrastive projection head.

    Architecture:
        PatchEmbedding -> [CLS] token + learnable positional encoding
        -> N x TransformerBlock -> LayerNorm -> CLS token
        -> projection head (MLP) for contrastive learning
    """

    def __init__(self, img_size: int = 100, patch_size: int = 10,
                 in_channels: int = 3, embed_dim: int = 256,
                 num_heads: int = 8, num_layers: int = 6,
                 mlp_ratio: float = 4.0, drop: float = 0.0,
                 proj_dim: int = 128):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size,
                                          in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(drop)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Contrastive projection head (2-layer MLP)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the CLS token representation (before projection head)."""
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x, _ = blk(x)

        x = self.norm(x)
        return x[:, 0]  # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised contrastive embeddings."""
        cls = self.forward_features(x)
        z = self.projection_head(cls)
        z = F.normalize(z, dim=-1)
        return z


# ---------------------------------------------------------------------------
# 2. Contrastive loss (NT-Xent / InfoNCE, SimCLR-style)
# ---------------------------------------------------------------------------

class NTXentLoss(nn.Module):
    """Normalised Temperature-scaled Cross Entropy Loss."""

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_i, z_j: (B, proj_dim) L2-normalised embeddings of the two views.
        """
        B = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)                       # (2B, D)
        sim = (z @ z.T) / self.temperature                      # (2B, 2B)

        # Mask out self-similarity on the diagonal
        mask = torch.eye(2 * B, device=sim.device, dtype=torch.bool)
        sim.masked_fill_(mask, -9e15)

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=sim.device),
            torch.arange(0, B, device=sim.device),
        ])
        return F.cross_entropy(sim, labels)


# ---------------------------------------------------------------------------
# 3. Dataset handling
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


class ContrastiveDataset(Dataset):
    """Wraps an ImageFolder so each __getitem__ returns (view1, view2, label)."""

    def __init__(self, base_dataset: datasets.ImageFolder,
                 transform: Callable):
        self.base = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        # base_dataset already loads PIL images when transform is None
        view1 = self.transform(img)
        view2 = self.transform(img)
        return view1, view2, label


def get_contrastive_transform(img_size: int = 100) -> transforms.Compose:
    """SimCLR-style augmentation pipeline for creating two views."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.4, contrast=0.4,
                saturation=0.4, hue=0.1,
            ),
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform(img_size: int = 100) -> transforms.Compose:
    """Deterministic transform used during evaluation / feature extraction."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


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


def build_dataloaders(
    data_dir: str,
    batch_size: int = 128,
    img_size: int = 100,
    num_workers: int = 4,
    subset_classes: list[str] | None = None,
) -> Tuple[DataLoader, DataLoader, datasets.ImageFolder, datasets.ImageFolder]:
    """Build contrastive training loader and plain evaluation loaders."""
    train_path = os.path.join(data_dir, "Training")
    test_path = os.path.join(data_dir, "Test")

    contrastive_tf = get_contrastive_transform(img_size)
    eval_tf = get_eval_transform(img_size)

    train_base = datasets.ImageFolder(train_path, transform=None)
    train_eval_ds = datasets.ImageFolder(train_path, transform=eval_tf)
    test_eval_ds = datasets.ImageFolder(test_path, transform=eval_tf)

    if subset_classes is not None:
        train_base = _filter_to_classes(train_base, subset_classes)
        train_eval_ds = _filter_to_classes(train_eval_ds, subset_classes)
        test_eval_ds = _filter_to_classes(test_eval_ds, subset_classes)
        print(f"[data] Using subset of {len(subset_classes)} classes: "
              f"{subset_classes}")

    train_contrastive = ContrastiveDataset(train_base, contrastive_tf)
    train_loader = DataLoader(
        train_contrastive, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )

    print(f"[data] Train: {len(train_base)} images, "
          f"Test: {len(test_eval_ds)} images, "
          f"Classes: {len(train_base.classes)}")

    return train_loader, None, train_eval_ds, test_eval_ds


# ---------------------------------------------------------------------------
# 4. Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: VisionTransformer,
    loader: DataLoader,
    criterion: NTXentLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
    epoch: int,
    print_every: int = 20,
) -> float:
    model.train()
    running_loss = 0.0
    total_steps = len(loader)

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for step, (view1, view2, _labels) in enumerate(pbar):
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)

        z_i = model(view1)
        z_j = model(view2)
        loss = criterion(z_i, z_j)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if (step + 1) % print_every == 0 or step == total_steps - 1:
            avg = running_loss / (step + 1)
            pbar.set_postfix(loss=f"{avg:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    if scheduler is not None:
        scheduler.step()

    return running_loss / total_steps


def train(args: argparse.Namespace) -> None:
    device = _get_device()
    print(f"[train] Using device: {device}")

    clone_fruits360(args.data_dir)

    subset = args.subset_classes if args.subset_classes else None
    train_loader, _, train_eval_ds, test_eval_ds = build_dataloaders(
        args.data_dir, args.batch_size, img_size=100,
        num_workers=args.num_workers, subset_classes=subset,
    )

    model = VisionTransformer(
        img_size=100,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        mlp_ratio=args.mlp_ratio,
        proj_dim=args.proj_dim,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model parameters: {total_params:,}")

    criterion = NTXentLoss(temperature=args.temperature)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loss_history: list[float] = []

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch, print_every=args.print_every,
        )
        loss_history.append(avg_loss)
        print(f"Epoch {epoch}/{args.epochs}  avg_loss={avg_loss:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if epoch % args.save_every == 0:
            path = ckpt_dir / f"vit_contrastive_ep{epoch}.pth"
            torch.save(model.state_dict(), path)
            print(f"  -> checkpoint saved to {path}")

    final_path = ckpt_dir / "vit_contrastive_final.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "losses": loss_history,
        "epoch": args.epochs,
        "class_names": train_eval_ds.classes,
        "config": {
            "img_size": 100,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "mlp_ratio": args.mlp_ratio,
            "proj_dim": args.proj_dim,
        },
    }, final_path)
    print(f"[train] Final model saved to {final_path}")

    # Quick linear-probe evaluation
    print("\n[eval] Running linear probe on test set …")
    eval_loader_train = DataLoader(
        train_eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    eval_loader_test = DataLoader(
        test_eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    train_feats, train_labels = extract_features(model, eval_loader_train, device)
    test_feats, test_labels = extract_features(model, eval_loader_test, device)

    lp_acc = linear_probe(train_feats, train_labels, test_feats, test_labels)
    print(f"[eval] Linear probe accuracy: {lp_acc:.2%}")

    knn_acc = compute_knn_accuracy(train_feats, train_labels,
                                   test_feats, test_labels, k=5)
    print(f"[eval] k-NN (k=5) accuracy:   {knn_acc:.2%}")


# ---------------------------------------------------------------------------
# 5. Evaluation helpers (importable)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(
    model: VisionTransformer,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CLS-token features for every sample in *dataloader*."""
    model.eval()
    all_features: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels in tqdm(dataloader, desc="Extracting features", leave=False):
        images = images.to(device, non_blocking=True)
        features = model.forward_features(images)
        all_features.append(features.cpu())
        all_labels.append(labels)

    return (
        torch.cat(all_features).numpy(),
        torch.cat(all_labels).numpy(),
    )


def linear_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    max_iter: int = 1000,
) -> float:
    """Fit a logistic-regression classifier and return test accuracy."""
    clf = LogisticRegression(max_iter=max_iter, solver="lbfgs", n_jobs=-1)
    clf.fit(train_features, train_labels)
    return float(clf.score(test_features, test_labels))


def compute_knn_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    k: int = 5,
) -> float:
    """k-Nearest-Neighbours classification accuracy."""
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn.fit(train_features, train_labels)
    return float(knn.score(test_features, test_labels))


@torch.no_grad()
def get_attention_maps(
    model: VisionTransformer,
    image: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Return attention weights from the **last** transformer block.

    Args:
        image: single image tensor (C, H, W) or batch (B, C, H, W).

    Returns:
        Attention map tensor of shape (B, num_heads, num_tokens, num_tokens).
    """
    model.eval()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)

    x = model.patch_embed(image)
    B = x.shape[0]
    cls_tokens = model.cls_token.expand(B, -1, -1)
    x = torch.cat([cls_tokens, x], dim=1)
    x = x + model.pos_embed
    x = model.pos_drop(x)

    attn_weights = None
    for blk in model.blocks:
        x, attn_weights = blk(x)

    return attn_weights  # from the last block


# ---------------------------------------------------------------------------
# 6. Utilities
# ---------------------------------------------------------------------------

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Vision Transformer with SimCLR contrastive learning "
                    "on Fruits-360 (100x100).",
    )
    # Training hyper-parameters
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=10)

    # Architecture
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--proj-dim", type=int, default=128)

    # Data subset
    parser.add_argument(
        "--subset-classes", type=str, nargs="+", default=None,
        help="Limit training to these class names (folder names in Training/)",
    )

    # Paths
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train(parse_args())
