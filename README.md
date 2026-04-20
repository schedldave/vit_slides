# Vision Transformers: From Attention to Fruits

A Quarto revealjs lecture (~1.5 hours) on Vision Transformers with live PyTorch code, trained on the Fruits-360 dataset using contrastive learning.

## Prerequisites

- Python 3.10+
- [Quarto CLI](https://quarto.org/docs/get-started/) (v1.4+)
- A Jupyter kernel (`ipykernel`)
- GPU recommended for training (CPU works but is slow)

## Setup

```bash
pip install -r requirements.txt
```

## Project Structure

| File | Description |
|------|-------------|
| `slides_vit_convnext_basics.qmd` | Basics primer — core concepts (CNN recap, tokens, attention, residuals, LayerNorm, GELU) with no code |
| `slides_convnext.qmd` | Modern CNNs lecture — from ResNet to ConvNeXt, with live PyTorch code |
| `slides_vit.qmd` | Vision Transformer lecture — attention and ViT classification, with live PyTorch code |
| `slides_contrastive.qmd` | Contrastive learning lecture — SimCLR on both backbones |
| `slides.qmd` | Legacy combined deck (kept for reference) |
| `train_convnext.py` / `train_vit_cls.py` / `train_contrastive.py` | Training scripts used by the decks |
| `requirements.txt` | Python dependencies |

### Suggested Lecture Order

1. `slides_vit_convnext_basics.qmd` — 20-minute primer, no code
2. `slides_convnext.qmd` — Modern CNNs
3. `slides_vit.qmd` — Vision Transformers
4. `slides_contrastive.qmd` — Self-supervised pre-training on both

## Usage

### 1. Render the slides

```bash
quarto render slides.qmd
```

This produces `slides.html` which you can open in any browser. The embedded Python cells execute during rendering, producing live plots and outputs.

### 2. Train the ViT (long-running)

```bash
python train_vit.py --epochs 50
```

This will:
- Clone the Fruits-360 dataset into `data/`
- Train a Vision Transformer with SimCLR-style contrastive learning
- Save checkpoints to `checkpoints/`
- Run a linear probe and k-NN evaluation at the end

### 3. Present

```bash
quarto preview slides.qmd
```

Opens the slides in a browser with live reload.

## Architecture

The ViT is implemented from scratch in pure PyTorch:

- **Patch Embedding**: 10x10 patches from 100x100 images (100 patches)
- **Transformer Blocks**: 6 layers, 8 attention heads, 256-dim embeddings
- **Contrastive Head**: 128-dim projection with L2 normalization
- **Loss**: InfoNCE / NT-Xent (SimCLR-style)

## Textbook Reference

Content is based on:
- [Ch. 26: Transformers](https://visionbook.mit.edu/transformers.html) — Foundations of Computer Vision (Torralba, Isola & Freeman)
- [Ch. 30: Representation Learning](https://visionbook.mit.edu/representation_learning.html) — Contrastive Learning section

## Dataset

[Fruits-360](https://github.com/fruits-360/fruits-360-100x100) — 174,700 images, 251 classes, 100x100 pixels (CC BY-SA 4.0).
