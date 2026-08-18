# CF2-WRD + CAM + Light-UNet for Weakly Supervised Wheat Stripe Rust Lesion Segmentation

This repository accompanies the manuscript:

**CAM-Threshold-Guided Weakly Supervised Lesion Segmentation and Relative Lesion-Burden Stratification of Wheat Stripe Rust Using CF2-WRD and Light-UNet**

**Authors:** Bojian Guo¹, Xin LI², Temirbaeva Nazgul Ismanovna³*  
**Affiliations:**  
¹ Department of Information Systems in Economics, Kyrgyz State Technical University named after I. Razzakov, 720044, Bishkek, Kyrgyz Republic  
² Department of Information Systems in Economics, Kyrgyz State Technical University named after I. Razzakov, 720044, Bishkek, Kyrgyz Republic  
³ Department of Information Systems in Economics, Kyrgyz State Technical University named after I. Razzakov, 720044, Bishkek, Kyrgyz Republic  
**Correspondence:** Kissia2009@mail.ru

## Overview

Dense lesion masks are expensive to annotate for large plant-disease image collections. This study investigates a low-annotation pipeline that transfers image-level disease information to pixel-level lesion cues. A dual-branch classifier, **CF2-WRD**, is first trained for 87-class image recognition. Grad-CAM is extracted from its fused feature representation, refined into lesion pseudo-labels, and used to supervise a compact **Light-UNet**. The resulting lesion predictions are constrained by an estimated leaf region and converted into a **relative lesion-to-leaf burden** for descriptive ranking and stratification.

<p align="center">
  <img src="assets/figures/workflow.png" width="96%" alt="Weakly supervised classification-to-segmentation workflow">
</p>

### Study highlights

- **34,694 RGB wheat images** organized into **87 image-level dataset class codes**.
- **CF2-WRD**, a dual-branch classifier combining MobileNetV2-like and EfficientNet-B0-like feature extractors with adaptive complementary feature fusion.
- Grad-CAM generated from the **fused feature representation** using the classifier-predicted class as the target.
- CAM-threshold ablation at **0.40, 0.45, 0.50, and 0.55** under a fixed downstream Light-UNet configuration.
- A compact **Light-UNet** with approximately **1.93 million trainable parameters**.
- Relative lesion-burden profiling based on predicted lesion pixels within an estimated leaf region.
- Reproducibility materials including class mappings, split manifests, training logs, threshold-ablation records, model definitions, utilities, and publication figures.

The study is designed as a characterization of **CAM-derived weak supervision**. Segmentation overlap metrics are measured against CAM-derived validation pseudo-labels rather than independently hand-delineated lesion masks. Likewise, the lesion-burden groups are dataset-relative and should not be interpreted as calibrated agronomic severity grades.

## Dataset and experimental split

The recovered experiment records contain **34,694 RGB images** organized into **87 image-level dataset class codes**. The class mappings use alphanumeric identifiers such as `1a`, `8b`, `11b`, and `32b`. These identifiers are preserved as dataset codes; biological meanings are not inferred where they are not explicitly documented by the source records.

| Split | Images |
|---|---:|
| Training | 27,834 |
| Validation | 3,430 |
| Test | 3,430 |
| **Total** | **34,694** |

The split manifests in [`data/splits/`](data/splits/) preserve the class code, class ID, filename, and split assignment. Exact image paths are disjoint across the three recovered partitions. Complete class-wise counts are provided in [`data/derived/CF2_WRD_87class_split_counts.csv`](data/derived/CF2_WRD_87class_split_counts.csv), and bidirectional class mappings are stored in [`data/class_mapping/`](data/class_mapping/).

## Method

### 1. CF2-WRD dual-branch classifier

CF2-WRD combines a **MobileNetV2-like branch** and an **EfficientNet-B0-like branch**. Each branch produces a 1,280-channel 7 × 7 feature map from a 224 × 224 RGB input. The branch outputs are projected to 512 channels and fused by the Adaptive Complementary Feature Fusion Module (ACFFM).

The complementary gate uses the cosine similarity between L2-normalized global branch descriptors together with the unnormalized pooled branch vectors to estimate sample-wise branch weights. In the implemented model, these weights act as residual gains, `(1 + w)F`, before channel attention and feature fusion. The final fused representation has shape 512 × 7 × 7 and is used for both 87-class classification and Grad-CAM extraction.

<p align="center">
  <img src="assets/figures/cf2_wrd_architecture.png" width="94%" alt="CF2-WRD architecture">
</p>

### 2. Grad-CAM pseudo-label generation

For each image, Grad-CAM is computed from the fused feature map using the **classifier-predicted class** as the target. The 7 × 7 heatmap is min-max normalized, resized to image resolution, and binarized using one of four CAM thresholds: **0.40, 0.45, 0.50, or 0.55**.

Pseudo-label refinement applies:

- 3 × 3 morphological opening;
- 5 × 5 morphological closing;
- removal of 8-connected components smaller than 80 pixels;
- an HSV-derived leaf-region constraint;
- exclusion of training pseudo-masks with fewer than 50 positive pixels.

<p align="center">
  <img src="assets/figures/pseudo_label_pipeline.png" width="94%" alt="Grad-CAM pseudo-label generation workflow">
</p>

### 3. Light-UNet segmentation

Light-UNet is a compact two-class U-shaped segmentation network with three downsampling stages. Encoder widths are **32, 64, 128, and 256 channels**, followed by three transposed-convolution decoder stages with skip connections. A final 1 × 1 convolution produces background/non-lesion and lesion logits. The network contains approximately **1.93 million trainable parameters**.

Training uses a combined pixel-wise cross-entropy and lesion-class Dice objective. The model definition is provided in [`code/models/light_unet.py`](code/models/light_unet.py).

<p align="center">
  <img src="assets/figures/light_unet_architecture.png" width="88%" alt="Light-UNet architecture">
</p>

### 4. Relative lesion-burden profiling

For descriptive burden profiling, the predicted lesion mask is intersected with the estimated leaf region and summarized as:

**relative lesion burden = predicted lesion pixels within leaf / leaf pixels × 100%**

A segmentation probability threshold of **0.80** was used for the full 3,430-image descriptive profiling analysis after an exploratory comparison with 0.50 on a 300-image subset.

## Training configuration

### CF2-WRD classifier

| Setting | Value |
|---|---|
| Input size | 224 × 224 RGB |
| Number of classes | 87 |
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| Batch size | 16 |
| Epochs | 30 |
| Loss | Cross-entropy |
| Dropout | 0.3 |
| Train augmentation | Resize, random horizontal flip, random rotation ±15° |
| Normalization | ImageNet mean/std |
| Learning-rate scheduler | None; fixed learning rate |
| Best-checkpoint rule | Highest validation accuracy |

### Light-UNet

| Setting | Value |
|---|---|
| Input size | 224 × 224 RGB |
| Classes | Background / lesion |
| Base channels | 32 |
| Parameters | ≈1.93 M |
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| Batch size | 16 |
| Maximum epochs | 30 |
| Loss | Cross-entropy + Dice |
| Dice smoothing constant | 1 × 10⁻⁶ |
| Best-checkpoint rule | Highest validation mIoU |

## Main results

### Image classification

CF2-WRD reached its highest validation accuracy at **epoch 29** and achieved:

- **Validation accuracy:** 0.8776
- **Test accuracy:** 0.8711

The epoch-level classifier log is available in [`results/classification/cf2_wrd_train_log.csv`](results/classification/cf2_wrd_train_log.csv).

### Branch-specific and fused Grad-CAM behavior

The two classifier branches exhibit complementary spatial responses. The MobileNetV2-like branch often produces broader activation, whereas the EfficientNet-B0-like branch is frequently more localized. The fused representation consolidates these cues while retaining the possibility that image-level classification errors can propagate into pseudo-label generation.

<p align="center">
  <img src="assets/figures/gradcam_branch_examples.jpg" width="92%" alt="Branch-specific and fused Grad-CAM examples">
</p>

### CAM-threshold ablation

For each CAM threshold, the reported row corresponds to the checkpoint with the highest validation mIoU. All metrics within a row therefore come from the same checkpoint.

| CAM threshold | Selected epoch | Lesion IoU | Dice | mIoU | Pixel accuracy |
|---:|---:|---:|---:|---:|---:|
| **0.40** | **14** | **0.5555** | **0.7101** | **0.6584** | 0.8238 |
| 0.45 | 17 | 0.5136 | 0.6739 | 0.6490 | 0.8306 |
| 0.50 | 20 | 0.4855 | 0.6480 | 0.6415 | 0.8349 |
| 0.55 | 18 | 0.4557 | 0.6206 | 0.6312 | 0.8379 |

Threshold **0.40** produced the highest agreement with its corresponding CAM-derived validation targets. Threshold **0.45** was retained as a more conservative exploratory operating point for subsequent relative lesion-burden profiling.

<p align="center">
  <img src="assets/figures/cam_threshold_ablation.png" width="72%" alt="Effect of CAM threshold on pseudo-label agreement">
</p>

Training-pool accounting by CAM threshold:

| CAM threshold | Initial images | Retained pseudo-labels | Excluded <50 px | Empty masks |
|---:|---:|---:|---:|---:|
| 0.40 | 27,834 | 27,803 | 31 | 20 |
| 0.45 | 27,834 | 27,774 | 60 | 28 |
| 0.50 | 27,834 | 27,744 | 90 | 45 |
| 0.55 | 27,834 | 27,695 | 139 | 78 |

Detailed threshold-specific Light-UNet training logs are available in [`results/segmentation/`](results/segmentation/).

### Representative pseudo-labels

At the selected operating threshold τ = 0.45, the Grad-CAM-to-mask pipeline produces spatially coherent candidate lesion regions in many correctly classified examples. Difficult or misclassified images can yield broader or less reliable pseudo-labels, reflecting the dependence of the weak-supervision stage on classifier behavior.

<p align="center">
  <img src="assets/figures/pseudo_label_examples.jpg" width="90%" alt="Representative Grad-CAM pseudo-label examples">
</p>

### Probability-threshold sensitivity

On a 300-image exploratory subset, increasing the segmentation probability threshold from 0.50 to 0.80 substantially reduced predicted lesion coverage:

| Probability threshold | Mean burden | Median burden | Images >30% burden |
|---:|---:|---:|---:|
| 0.50 | 55.02% | 52.90% | 98.33% |
| 0.80 | 29.63% | 31.39% | 53.00% |

This sensitivity analysis supports reporting the area ratio as a **model-derived relative burden indicator** rather than as a calibrated disease-severity measurement.

### Relative lesion-burden distribution

Using CAM threshold 0.45 for pseudo-label training and segmentation probability threshold 0.80 for descriptive inference, the 3,430-image profiling split had empirical quartiles of:

- **Q1:** 15.7567%
- **Median:** 27.7772%
- **Q3:** 37.6485%

These boundaries define four dataset-relative groups containing **858 low**, **857 medium**, **857 high**, and **858 very-high** images.

<p align="center">
  <img src="assets/figures/relative_burden_distribution.png" width="78%" alt="Distribution of predicted relative lesion burden">
</p>

<p align="center">
  <img src="assets/figures/relative_burden_examples.jpg" width="88%" alt="Representative relative lesion-burden groups">
</p>

## Interpretation and scope

Two distinctions are central to interpreting the reported results:

1. **Pseudo-label agreement is not manual-mask segmentation accuracy.** The validation masks were generated by the same CAM-based weak-supervision pipeline as the training pseudo-labels. Lesion IoU, Dice, mIoU, and pixel accuracy therefore quantify agreement with the CAM-derived target distribution rather than accuracy against independently hand-delineated lesion masks.
2. **Relative lesion burden is not calibrated agronomic severity.** No independent expert severity scale or manually delineated lesion/leaf reference set was used to calibrate the reported area ratios. The quartile groups are intended for within-dataset ranking and descriptive stratification.

The recovered train, validation, and test manifests are disjoint at the exact image-path level. The available records do not establish group-level independence by plant, field plot, or acquisition session, so no stronger split-independence claim is made here.

## Repository contents

- [`code/models/`](code/models/) — CF2-WRD and Light-UNet model definitions.
- [`code/utils/`](code/utils/) — segmentation dataset loading, leaf-mask extraction, inference, lesion-to-leaf burden calculation, and visualization utilities.
- [`data/class_mapping/`](data/class_mapping/) — bidirectional mappings for the 87 dataset class codes.
- [`data/splits/`](data/splits/) — training, validation, and test split manifests.
- [`data/derived/`](data/derived/) — class-wise split counts derived from the recovered manifests.
- [`results/classification/`](results/classification/) — CF2-WRD epoch-level training log.
- [`results/segmentation/`](results/segmentation/) — CAM-threshold Light-UNet training logs and pseudo-label sample accounting.
- [`results/summary/`](results/summary/) — key experimental summary records.
- [`assets/figures/`](assets/figures/) — workflow, architecture, ablation, pseudo-label, and burden-profile figures used to summarize the study.
- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — definitions for the released tabular records.

## Repository structure

```text
.
├── README.md
├── CITATION.cff
├── requirements.txt
├── assets/
│   └── figures/                 # Method schematics and result figures
├── code/
│   ├── models/
│   │   ├── cf2_wrd.py
│   │   └── light_unet.py
│   └── utils/
│       ├── seg_dataset.py
│       └── seg_infer.py
├── data/
│   ├── class_mapping/           # 87-class code mappings
│   ├── splits/                  # Train/validation/test manifests
│   └── derived/                 # Per-class split counts
├── results/
│   ├── classification/          # CF2-WRD epoch log
│   ├── segmentation/            # CAM-threshold Light-UNet logs
│   └── summary/                 # Key experimental results
├── metadata/
│   ├── experiment_metadata.json
│   └── repository_inventory.csv
└── docs/
    └── DATA_DICTIONARY.md
```

## Minimal code example

The CF2-WRD and Light-UNet model definitions can be instantiated directly from the included PaddlePaddle source files:

```python
from pathlib import Path
import sys

sys.path.append(str(Path("code/models").resolve()))

from cf2_wrd import build_cf2_wrd
from light_unet import LightUNet

classifier = build_cf2_wrd(num_classes=87)
segmenter = LightUNet(num_classes=2, base_ch=32)
```

The segmentation utility module [`code/utils/seg_infer.py`](code/utils/seg_infer.py) contains leaf-mask extraction, probability-thresholded lesion inference, lesion-to-leaf ratio calculation, and overlay generation.

## Software dependencies

The source and analysis records use the following Python ecosystem:

- PaddlePaddle
- NumPy
- Pandas
- Pillow
- OpenCV
- Matplotlib

A minimal package list is provided in [`requirements.txt`](requirements.txt).

## Citation

If you use this repository, please cite the associated manuscript:

> Bojian Guo, Xin LI, Temirbaeva Nazgul Ismanovna. **CAM-Threshold-Guided Weakly Supervised Lesion Segmentation and Relative Lesion-Burden Stratification of Wheat Stripe Rust Using CF2-WRD and Light-UNet.**

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).

## Contact

**Temirbaeva Nazgul Ismanovna**  
Department of Information Systems in Economics  
Kyrgyz State Technical University named after I. Razzakov  
Bishkek, Kyrgyz Republic  
Email: **Kissia2009@mail.ru**
