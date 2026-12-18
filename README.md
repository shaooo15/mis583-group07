# MIS583 Deep Learning Final Project — Group 07

## Spending a Fixed Token-Merging Budget in Vision Transformers: Per-Image Difficulty vs. Salience-Aware Matching

**Team Members (Group 07)**
- M154020002 陳思卉
- M154020006 邵郁婷
- M154020013 蔡佳倚

---

## Overview

Token Merging (**ToMe**) accelerates pretrained Vision Transformers (ViTs) without retraining by merging the $r$ most similar token pairs in every layer, using the same $r$ for every image. In this project, we study how a **fixed average compute budget (exact GFLOPs)** should be spent in a training-free setting on **DeiT-S** (`deit_small_patch16_224`) and **ImageNetV2** (2,000 calibration / 8,000 test images, evaluated over 5 random splits with paired bootstrap 95% confidence intervals).

We investigate two directions:
1. **Between images (Difficulty-Aware Allocation)**: Assigning each image a merge budget based on training-free difficulty signals (JPEG bpp, early read-out uncertainty, token dissimilarity) under an explicit average-GFLOPs constraint, with a random-grouping control.
2. **Within an image (Salience-Aware Matching)**: Reusing the already-computed class-token attention to lower the matching score of salient foreground tokens so background tokens are merged first—at **identical token counts and GFLOPs** (zero extra parameters or training).

---

## Key Findings

- **Per-image difficulty allocation does not beat fixed-$r$ ToMe** (all 5-split average gaps within $\pm 0.2\text{ pp}$). We trace this to:
  1. **Concave accuracy–compute penalty** (mixing large and small $r$ loses accuracy compared to a uniform $r$ at the same average cost),
  2. **Calibration noise** on ~667 images per group, and
  3. **Layer placement dominating image identity** (leaving early layers unmerged improves far more than any per-image signal).
- **Salience-aware matching gives consistent gains at aggressive merge rates** at identical GFLOPs and throughput (`352` vs. `349 img/s` on Colab T4):
  - Positive in **18 / 20** split–rate comparisons across 5 splits (~`+0.5 pp` representative gain at $r=14, 16$; up to `+0.70 pp` on the main split).
  - Outperforms **feature-affinity salience** (AdaMerge-style) by up to **`+0.86 pp`** under one shared implementation.
  - Outperforms **EViT-style pruning** (without fine-tuning) by **`0.6–2.2 pp`** at aggressive budgets (below 3 GFLOPs).
  - Still adds up to **`+0.89 pp`** on top of leaving the first 2 blocks unmerged (`[0]^2 + [r]^10`), while a global per-image similarity threshold adds no significant gain beyond salience.

---

## Repository Structure

```text
mis583-group07/
├── README.md                            # Project summary and usage guide
├── step1_baseline (1).ipynb             # ToMe reimplementation, verification, fixed-r baseline & exact GFLOPs
├── step2_difficulty (1).ipynb           # JPEG bpp difficulty signal, allocation search & random-grouping control
├── step3_early_signals (2).ipynb        # Early read-out & token dissimilarity signals (first 3 blocks unmerged)
├── step4_adaptive_salience_tome.ipynb   # Class-token salience-aware matching & global similarity threshold
├── step5_ablation (1).ipynb             # Matched-compute ablation, feature-affinity salience & 5-split robustness
└── step6_evit (1).ipynb                 # EViT-style pruning baseline (no fine-tuning), throughput & qualitative results
```

---

## Environment & How to Run

All experiments were run on **Google Colab (Tesla T4 GPU)** with PyTorch and `timm`.

1. Open any notebook in **Google Colab** and set **Runtime → Change runtime type → T4 GPU**.
2. Install dependencies (already included in the first cell of each notebook):
   ```bash
   pip install timm scipy matplotlib
   ```
3. **Dataset**: Each notebook automatically downloads **ImageNetV2 (matched-frequency)** from Hugging Face (`vaishaal/ImageNetV2`) and uses a fixed stratified 2,000 / 8,000 calibration/test split (`split.json`).
4. Run notebooks sequentially starting from **Step 1** (which generates the baseline accuracy table and data split).

---

## External Code & Data

- **Model (`deit_small_patch16_224`)**: [`timm`](https://github.com/huggingface/pytorch-image-models)
- **Dataset (ImageNetV2 matched-frequency)**: [Hugging Face (`vaishaal/ImageNetV2`)](https://huggingface.co/datasets/vaishaal/ImageNetV2)
- **Reference implementations**: [ToMe](https://github.com/facebookresearch/tome), [EViT](https://github.com/youweiliang/evit)
