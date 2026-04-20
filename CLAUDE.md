# Project: Quarto CV Slides

Three slide decks with accompanying training scripts and evaluation notebooks
for teaching ConvNeXt, ViT, and contrastive learning using the Fruits-360 dataset.

## Dataset: Fruits-360 (Grouped Classes)

All training uses 10 grouped superclasses, each merging 5 visually distinct
folders from the Fruits-360 100x100 dataset:

| Class    | Folder 1            | Folder 2            | Folder 3              | Folder 4             | Folder 5             |
|----------|---------------------|---------------------|-----------------------|----------------------|----------------------|
| Apple    | Apple Braeburn 1    | Apple Golden 1      | Apple Granny Smith 1  | Apple Pink Lady 1    | Apple Red Delicious 1|
| Banana   | Banana 1            | Banana 3            | Banana 4              | Banana Lady Finger 1 | Banana Red 1         |
| Cherry   | Cherry 1            | Cherry Rainier 1    | Cherry Sour 1         | Cherry Wax Black 1   | Cherry Wax Yellow 1  |
| Cucumber | Cucumber 1          | Cucumber 3          | Cucumber 5            | Cucumber 7           | Cucumber 9           |
| Grape    | Grape 1             | Grape Blue 1        | Grape Pink 1          | Grape White 1        | Grape White 2        |
| Peach    | Peach 1             | Peach 2             | Peach 3               | Peach 5              | Peach Flat 1         |
| Pear     | Pear Abate 1        | Pear Forelle 1      | Pear Kaiser 1         | Pear Red 1           | Pear Williams 1      |
| Pepper   | Pepper 1            | Pepper Green 1      | Pepper Orange 1       | Pepper Red 1         | Pepper Yellow 1      |
| Plum     | Plum 1              | Plum 2              | Plum 3                | Plum 4               | Plum 5               |
| Tomato   | Tomato 1            | Tomato Cherry Red 1 | Tomato Heart 1        | Tomato Maroon 1      | Tomato Yellow 1      |

Grouping is enabled by default (`--use-groups`). Pass `--no-groups` to use raw
folder names, optionally with `--subset-classes`.

## DGX1 Training

### Connection

```bash
ssh dgx1    # alias in ~/.ssh/config  (193.170.124.51, user mtd-bambi, via jump-dgx1)
```

### GPU allocation

Use GPUs 2-4 only. Default to GPU 3 for single jobs.

```bash
# single-GPU job (default)
docker run --gpus '"device=3"' ...

# parallel jobs on separate GPUs
docker run --gpus '"device=2"' ...   # job A
docker run --gpus '"device=3"' ...   # job B
docker run --gpus '"device=4"' ...   # job C
```

### Docker image

```
nvcr.io/nvidia/pytorch:24.01-py3
```

V100 compatible, PyTorch 2.2.0, CUDA 12.3, includes sklearn.

### Data location on DGX1

```
~/vit_training/data/Training/
~/vit_training/data/Test/
```

### Training commands (inside Docker container)

```bash
# 1. ConvNeXt classification (30 epochs)
python train_convnext.py --epochs 30 --data-dir data

# 2. ViT classification (30 epochs)
python train_vit_cls.py --epochs 30 --data-dir data

# 3. Contrastive ViT (50 epochs)
python train_contrastive.py --backbone vit --epochs 50 --data-dir data

# 4. Contrastive ConvNeXt (50 epochs)
python train_contrastive.py --backbone convnext --epochs 50 --data-dir data
```

### Full workflow

```bash
# Copy scripts to DGX1
scp train_convnext.py train_vit_cls.py train_contrastive.py dgx1:~/vit_training/

# Run training (example: ConvNeXt on GPU 3)
ssh dgx1 "docker run --gpus '\"device=3\"' --rm \
  -v ~/vit_training:/workspace -w /workspace \
  nvcr.io/nvidia/pytorch:24.01-py3 \
  python train_convnext.py --epochs 30 --data-dir data"

# Copy checkpoints back
scp dgx1:~/vit_training/checkpoints/*.pth checkpoints/
```

## File overview

| File                      | Purpose                                        |
|---------------------------|-------------------------------------------------|
| `train_convnext.py`       | ConvNeXt classification training                |
| `train_vit_cls.py`        | ViT classification training                     |
| `train_contrastive.py`    | SimCLR contrastive training (ViT or ConvNeXt)   |
| `evaluate_convnext.ipynb` | ConvNeXt evaluation plots                       |
| `evaluate_vit.ipynb`      | ViT evaluation plots                            |
| `evaluate_contrastive.ipynb` | Contrastive dual-backbone evaluation         |
| `slides_convnext.qmd`     | ConvNeXt lecture slides                         |
| `slides_vit.qmd`          | ViT lecture slides                              |
| `slides_contrastive.qmd`  | Contrastive learning lecture slides             |
