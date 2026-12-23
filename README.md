# MIS583 Deep Learning Final Project — Group 07

**Spending a Fixed Token-Merging Budget in Vision Transformers: Per-Image Difficulty vs. Salience-Aware Matching**

## Team Members (Group 07)

- M154020002 陳思卉
- M154020006 邵郁婷
- M154020013 蔡佳倚

## Overview

Token Merging (ToMe) accelerates pretrained Vision Transformers (ViTs) without retraining by merging the *r* most similar token pairs in every layer, using the same *r* for every image. In this project, we study how a fixed average compute budget (exact GFLOPs) should be spent in a training-free setting.

- **Main model:** DeiT-S (`deit_small_patch16_224`)
- **Second model:** DeiT-B (`deit_base_patch16_224`), used to replicate the key within-image comparisons
- **Data:** ImageNetV2 matched-frequency, split per class into 2,000 calibration / 8,000 test images
- **Statistics:** paired bootstrap 95% confidence intervals; DeiT-S results are checked on 5 random splits, DeiT-B on the main split (seed 0)

We investigate two directions:

1. **Between images (difficulty-aware allocation):** assign each image a merge budget based on training-free difficulty signals (JPEG bpp, early read-out uncertainty, token dissimilarity) under an explicit average-GFLOPs constraint, with a random-grouping control.
2. **Within an image (salience-aware matching):** reuse the already-computed class-token attention to lower the matching score of salient tokens, so background tokens are merged first, at identical token counts and GFLOPs (no extra parameters, no training).

## Key Findings

**Per-image difficulty allocation does not beat fixed-*r* ToMe** (all 5-split average gaps within ±0.2 pp). We trace this to:

1. the concave accuracy–compute curve (mixing large and small *r* loses accuracy compared to a uniform *r* at the same average cost),
2. calibration noise with about 667 images per group, and
3. layer placement mattering far more than image identity (leaving early layers unmerged helps more than any per-image signal).

**Salience-aware matching helps at aggressive merge rates**, at identical GFLOPs and throughput (352 vs. 349 img/s on a Colab T4):

- Positive in 18 / 20 split–rate comparisons on DeiT-S (representative gain about +0.5 pp at *r* = 14, 16; up to +0.70 pp on the main split).
- Outperforms feature-affinity salience (AdaMerge-style) by up to +0.86 pp under one shared implementation.
- Adds up to +0.89 pp on top of leaving the first 2 blocks unmerged (`[0]^2 + [r]^10`); a global per-image similarity threshold adds no significant gain beyond salience.
- With the same class-token signal, ordering merges degrades far more gracefully than EViT-style pruning (no fine-tuning): pruning falls 0.6–2.2 pp behind placement + salience below 3 GFLOPs.
- **Replicated on DeiT-B:** the salience gain again grows with the merge rate (+0.57, +0.84, +0.88 pp at *r* = 12, 14, 16, all significant), and EViT-style pruning again collapses at the most aggressive budget.

## Repository Structure

```
mis583-group07/
├── README.md                            # Project summary and usage guide
├── step1_baseline (1).ipynb             # ToMe reimplementation, verification, fixed-r baseline & exact GFLOPs
├── step2_difficulty (1).ipynb           # JPEG bpp difficulty signal, allocation search & random-grouping control
├── step3_early_signals (2).ipynb        # Early read-out & token dissimilarity signals (first 3 blocks unmerged)
├── step4_adaptive_salience_tome.ipynb   # Class-token salience-aware matching & global similarity threshold
├── step5_ablation (1).ipynb             # Matched-compute ablation, feature-affinity salience & 5-split robustness
└── step6_evit (1).ipynb                 # EViT-style pruning baseline (no fine-tuning), throughput & qualitative 
├── step7_deitb (1).ipynb              # DeiT-B replication: salience vs. ToMe, EViT-style pruning
└── results.zip                          # Experimental results and saved outputs

```

## Environment & How to Run

All experiments were run on Google Colab (Tesla T4 GPU) with PyTorch and `timm`.

1. Open a notebook in Google Colab and set **Runtime → Change runtime type → T4 GPU**.
2. Dependencies are installed in the first cell of each notebook:
   ```
   pip install timm scipy matplotlib
   ```
3. Each notebook mounts Google Drive and saves its results under `MyDrive/MIS583_project/`. Cached results are reloaded on re-runs, so a disconnected session can resume.
4. Each notebook downloads ImageNetV2 (matched-frequency) from Hugging Face if it is not already present.
5. **Run Step 1 first.** It creates the calibration/test split (`split.json`) and the labels file (`correct_fixed_r.npz`) that every later step reads. Steps 2–7 can then be run in order.

Approximate run time on a T4: Step 7 (DeiT-B) takes about 40–60 minutes.

## External Code & Data

- Models: `deit_small_patch16_224` and `deit_base_patch16_224` from [timm](https://github.com/huggingface/pytorch-image-models)
- Dataset: ImageNetV2 matched-frequency, [vaishaal/ImageNetV2 on Hugging Face](https://huggingface.co/datasets/vaishaal/ImageNetV2)
- Reference implementations: [ToMe](https://github.com/facebookresearch/tome), [EViT](https://github.com/youweiliang/evit)

ToMe was reimplemented on top of unmodified `timm` blocks, because the official ToMe patch pins an old `timm` version.
