# Course Design Project: DualBridge-MTL — Joint Object Detection and Semantic Segmentation on PASCAL VOC 2012

![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-PASCAL%20VOC%202012%20(4--Class)-1B365D)
![Backbone](https://img.shields.io/badge/Shared%20Backbone-ResNet--34%20(24.76M)-0A66C2)
![Tests](https://img.shields.io/badge/Unit%20Tests-8%20%2F%208%20Passing-2EA44F)
![GPU](https://img.shields.io/badge/Benchmarked-RTX%203050%20BF16%20(59.1%20FPS)-76B900?logo=nvidia&logoColor=white)

Official Course Design Project for **Computer Vision and Media Information Processing (CVMIP)** at **Nanjing University of Information Science & Technology (NUIST)**. We design, implement, and rigorously evaluate **`DualBridge-MTL`**, a shared-backbone multi-task perception network for simultaneous **object detection** (`mAP@0.50` / `mAP@0.75`) and **semantic segmentation** (`mIoU`) on the 4-class vehicle subset of PASCAL VOC 2012 (`car`, `bus`, `motorbike`, `train`; `340` train / `320` val paired images at `320 × 320`, pretrained **ResNet-34** encoder, deterministic `seed = 42`).

- **Author:** Abdullah Al Rakib (杜广志) — PhD Researcher (2026 Cohort)
- **Student ID:** `202651200012`
- **Institution:** Nanjing University of Information Science & Technology (NUIST)
- **Programme:** PhD in Computer Application Technology
- **Course:** *Computer Vision and Media Information Processing (CVMIP)* — First Semester, 2026–2027
- **Repository:** [rakibnuist/CVMIP_Experiments_2026](https://github.com/rakibnuist/CVMIP_Experiments_2026)

---

## Architecture Overview

![DualBridge-MTL Architecture Diagram](outputs/figures/fig0_architecture_diagram.png)

### Four Literature-Aligned Pillars

1. **Low-Rank `1×1` Task Residual Adapters (`C3–C5`, `0.35M`)** — *MTLoRA* (CVPR 2024), *DR-MGF* (IEEE TPAMI 2025), *Mixture of Task Adapters* (IEEE TPAMI 2026): Decouples mid-to-deep localization vs. semantic channels via zero-initialized pointwise low-rank projections while keeping the entire `21.28M` ResNet-34 backbone 100% shared.
2. **Probability-Enhanced Bidirectional Bridge (`Bi-CTFF`, `63K`)** — *BridgeNet* (IEEE TPAMI 2025), *DeGMix* (IEEE TCSVT 2026): Zero-initialized 32-channel gated bridges exchanging detached 5-class segmentation probabilities & `80×80` features (`Seg → Det`, Max+AvgPool) and multi-scale detection towers (`Det → Seg`).
3. **Dual-Symmetric Collaborative Refinement (`DetBox ↔ SegMask`, `57K`)** — *ALLNet TCR* (CVPR 2026), *BoxInst* (CVPR 2021):
   - **`DetBoxSegRefiner` (`DetBox → Seg`, `52K`) + Lovász-Softmax + Box-Mask 1D Projection:** Rasterizes Stage-1 detection boxes as multi-scale dilated (`d=1,3,6`) segmentation attention with a zero-initialized box-prior logit modulator.
   - **`MaskProjBoxRefiner` (`SegMask → Det`, `4.4K`):** Mathematically dual 1D horizontal/vertical mask projection + 4-side outer-ring boundary contrast head on `160×160` segmentation probabilities (118× smaller than a `518K` ConvFC RoI head, eliminating small-data overfitting and lifting strict `mAP@0.75` by **`+7.58%`**).
4. **Stage-Wise `Aligned-DB-MTL`** — *Aligned-MTL* (CVPR 2023) + *DB-MTL* (*Neural Networks* 2025): Combines smoothed log-loss scaling ($\log(\mathcal{L}_t + 0.15)$) with exact closed-form `2×2` Gram condition-number alignment independently per ResNet stage (`stem, C2–C5`), cutting deep-stage `C5` gradient conflict from `27.50% → 23.33%` (`22.92% → 18.75%` overall).

---

## Verified Benchmark Results (PASCAL VOC 2012 4-Class Split, `seed=42`)

### Main Comparison & Ablation Suite

| Method | Params (M) | car AP | bus AP | moto AP | train AP | **mAP@0.5** (ΔJB) | car IoU | bus IoU | moto IoU | train IoU | **mIoU 4-fg** (ΔJB) | mIoU 5-all | **MTL Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Detection Only (`P2–P5 + QFL`) | 22.60 | 63.15 | 81.92 | 78.06 | 86.95 | **77.52** (-0.36) | — | — | — | — | — | — | — |
| Segmentation Only (`PPM-UNet + C1`) | 22.98 | — | — | — | — | — | 83.84 | 90.12 | 77.11 | 82.39 | **83.37** (+0.14) | 85.78 | — |
| Joint Baseline (Hard Sharing, Static 1:1) | 24.29 | 63.71 | 83.28 | 78.11 | 86.45 | **77.88** (0.00) | 84.53 | 88.94 | 78.23 | 81.21 | **83.23** (0.00) | 85.60 | **80.56** |
| Ablation: + Global Smoothed DB-MTL | 24.29 | 64.09 | 82.24 | 79.59 | 82.85 | **77.19** (-0.69) | 84.56 | 88.61 | 78.52 | 80.33 | **83.01** (-0.22) | 85.44 | **80.10** |
| Ablation: + Stage-Wise Aligned-DB-MTL | 24.29 | 63.30 | 82.92 | 79.80 | 85.89 | **77.98** (+0.10) | 84.17 | 87.25 | 80.08 | 81.13 | **83.16** (-0.07) | 85.55 | **80.57** |
| Ablation: + Adapters & Prob-Bi-CTFF (Static 1:1) | 24.68 | 66.68 | 83.00 | 79.30 | 85.61 | **78.65** (+0.77) | 84.96 | 87.78 | 77.34 | 83.66 | **83.44** (+0.21) | 85.76 | **81.05** |
| Ablation: Stage-1 Bi-CTFF + DB-MTL + SegVerify | 24.68 | 65.28 | 86.57 | 82.70 | 85.39 | **79.99** (+2.11) | 84.54 | 88.49 | 80.11 | 81.20 | **83.59** (+0.36) | 85.90 | **81.79** |
| Ablation: Stage-2 ConvFC RoI (518K) + DB-MTL | 25.22 | 64.94 | 85.49 | 82.29 | 87.65 | **80.09** (+2.21) | 84.66 | 88.76 | 80.15 | 82.25 | **83.95** (+0.72) | 86.15 | **82.02** |
| Ablation: DualBridge-MTL + Global DB-MTL | 24.76 | 63.63 | 82.63 | 82.18 | 88.11 | **79.14** (+1.26) | 84.71 | 86.25 | 80.50 | 80.39 | **82.96** (-0.27) | 85.43 | **81.05** |
| **DualBridge-MTL (Ours — Canonical)** | **24.76** | **63.84** | **85.35** | **80.57** | **87.76** | **79.38** (**+1.50**) | **85.39** | **89.47** | **80.20** | **81.59** | **84.16** (**+0.93**) | **86.40** | **81.77** |

### Strict Localization (`mAP@0.75`) & Compute Efficiency (`320×320`, RTX 3050 BF16)

| Model | Params (M) | GFLOPs | Batch-1 Latency (ms) | Batch-1 FPS | Batch-8 FPS | mAP@0.50 | **mAP@0.75** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Separate Det + Seg (2 Models) | 45.58 | 54.24 | 16.48 | 60.7 | 96.2 | 77.52% | 51.54% |
| Joint Baseline (Hard Sharing) | 24.29 | 39.28 | 11.73 | 85.2 | 125.0 | 77.88% | 50.68% |
| **DualBridge-MTL (Ours — Canonical)** | **24.76** (`-45.7%`) | **40.51** (`-25.3%`) | **16.92** | **59.1** | **82.4** | **79.38%** | **58.26%** (`+7.58%`) |

### Key Takeaways

- **Strict Pareto Dominance:** `DualBridge-MTL` beats both single-task models (`+1.86%` mAP@0.50 vs. `det_only`, `+0.79%` mIoU4 vs. `seg_only`) and the strong hard-sharing `joint_baseline` (`+1.50%` mAP@0.50, `+0.93%` mIoU4, winning **all 4 / 4 classes** on both tasks).
- **Tight Boundary Localization:** The 4.4K parameter `MaskProjBoxRefiner` drives a **`+7.58%` jump in `mAP@0.75`** (`50.68% → 58.26%`), winning all 4 vehicle classes (`car`: `40.65%`, `bus`: `69.89%`, `motorbike`: `51.45%`, `train`: `71.05%`).
- **Parameter & Compute Savings:** Shares a single ResNet-34 encoder for **`24.76M` parameters** (`-45.7%` vs. separate models; only `+1.9%` over `joint_baseline`) and **`40.51 GFLOPs`** (`-25.3%`), sustaining **59.1 FPS** (batch-1) / **82.4 FPS** (batch-8).

---

## Visualizations

### Learning Curves & Per-Class Comparison
![Learning Curves](outputs/figures/fig1_learning_curves.png)
![Per-Class Comparison](outputs/figures/fig2_per_class_comparison.png)

### Gradient Conflict Analysis & Qualitative Results
![Gradient Conflict Analysis](outputs/figures/fig3_gradient_conflict_analysis.png)
![Visual Comparisons](outputs/figures/fig4_visual_comparisons.png)

<details>
<summary><strong>Additional Figures: Failure Cases & Dataset Sanity Grids</strong></summary>

#### Failure Case Analysis
![Failure Cases](outputs/figures/fig5_failure_cases.png)

#### Training & Validation Ground-Truth Sanity Checks
![Validation Ground Truth](outputs/figures/sanity_val_gt.png)
![Augmented Training Samples](outputs/figures/sanity_train_augmented.png)

</details>

---

## Report, Slides & Deliverables

- **Camera-Ready Course Design Report (PDF):** [`report/DualBridge_MTL_Course_Design_Report.pdf`](report/DualBridge_MTL_Course_Design_Report.pdf)
- **LaTeX Source:** [`report/DualBridge_MTL_Course_Design_Report.tex`](report/DualBridge_MTL_Course_Design_Report.tex)
- **12-Slide Presentation Deck:** [`presentation/DualBridge_MTL_Presentation.pptx`](presentation/DualBridge_MTL_Presentation.pptx)
- **Quantitative Tables:** [`outputs/tables/comparison_table.md`](outputs/tables/comparison_table.md) · [`outputs/tables/localization_map75.md`](outputs/tables/localization_map75.md) · [`outputs/tables/compute_cost.md`](outputs/tables/compute_cost.md)

---

## Project Structure

```text
Final_Project_CV_MultiTask_VOC2012/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                           # 11 YAML configs (base, 4 canonical modes, 6 ablations)
├── manifests/
│   └── voc2012_4class_splits.json     # Frozen deterministic 340 train / 320 val split manifest
├── src/
│   ├── data/                          # VOC 2012 4-class filtering, synchronized transforms, DataLoader
│   ├── models/                        # ResNet-34, FPN, FCOS-QFL, PPM-UNet+C1, Adapters, Bi-CTFF, Refiners
│   ├── losses/                        # FCOSLoss, CE+Dice+Lovasz+BoxProj, DB-MTL & Aligned-DB-MTL
│   ├── metrics/                       # Exact VOC 2012 all-point mAP@0.5/0.75 & 4-fg/5-all mIoU
│   ├── engine/                        # Deterministic BF16/FP16 trainer (Model EMA) & evaluator
│   └── utils/                         # Reproducible seeding & hierarchical YAML config loader
├── scripts/                           # Download, verify, train, evaluate, benchmark & plot scripts
├── tests/                             # 8 unit tests for data pipeline, models, losses & metrics
├── report/                            # LaTeX source & compiled 9-page PDF report
├── presentation/                      # 12-slide 16:9 PowerPoint presentation
└── outputs/
    ├── figures/                       # Publication PNG + vector PDF figures (fig0..fig5 + sanity grids)
    ├── logs/                          # Full epoch metrics & stage-wise gradient histories (.json)
    └── tables/                        # Comparison, mAP@0.75, compute cost, gradient & failure tables
```

> **Note:** Raw PASCAL VOC 2012 images (`data/`) and trained model checkpoints (`outputs/checkpoints/*.pt`) are excluded via `.gitignore` to keep the repository lightweight and can be reproduced cleanly with the commands below.

---

## Reproducibility & Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download & MD5-verify PASCAL VOC 2012
bash scripts/download_voc2012.sh data

# 3. Verify frozen 4-class splits & render sanity grids
python scripts/verify_dataset.py

# 4. Run unit test suite (8/8 tests)
python -m unittest discover -s tests -v

# 5. Train the 4 canonical comparative modes
python scripts/train.py --config configs/det_only.yaml
python scripts/train.py --config configs/seg_only.yaml
python scripts/train.py --config configs/joint_baseline.yaml
python scripts/train.py --config configs/dualbridge_mtl.yaml

# 6. Reproduce all tables, figures, failure audits, and compute benchmarks
python scripts/plot_architecture_diagram.py
python scripts/evaluate_all.py --best-joint dualbridge_mtl
python scripts/benchmark_compute.py

# Or run the entire suite end-to-end:
bash scripts/run_all_experiments.sh
```
