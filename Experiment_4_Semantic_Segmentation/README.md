# Experiment 4: Semantic Segmentation with Deep Learning (UNet & DeepLabV3)

![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-PASCAL%20VOC%202012-1B365D)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)

Comparative evaluation of semantic segmentation architectures (**DeepLabV3-ResNet50** and **UNet-ResNet34**) and transfer learning schedules (**Feature Extraction**, **Full Fine-Tuning**, and **Progressive Unfreezing**) on the **PASCAL VOC 2012** benchmark.

- **Author:** Abdullah Al Rakib (杜广志) — PhD Researcher (2026 Cohort)
- **Student ID:** `202651200012`
- **Institution:** Nanjing University of Information Science & Technology (NUIST)
- **Programme:** PhD in Computer Application Technology
- **Repository:** [rakibnuist/CVMIP_Experiments_2026](https://github.com/rakibnuist/CVMIP_Experiments_2026)

---

## Repository Structure

```text
Experiment_4_Semantic_Segmentation/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Experiment_4_Semantic_Segmentation_2.ipynb   # Executed Colab notebook (all outputs preserved)
├── reports/
│   ├── Experiment_4_Report_(202651200012).docx      # Editable Word report
│   └── Experiment_4_Semantic_Segmentation_Report.pdf
├── assets/
│   ├── loss_and_miou_curves.png                     # Training/validation loss & mIoU curves
│   ├── metrics_bar_chart.png                        # 4-metric comparison bar chart
│   ├── segmentation_comparison.png                  # Original vs. GT vs. UNet vs. DeepLabV3
│   └── gradcam_error_analysis.png                   # Grad-CAM + pixel error maps
└── results/
    ├── results_table.csv                            # Final summary metrics
    └── results_summary.json                         # Full epoch-by-epoch histories & summaries
```

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Dataset** | PASCAL VOC 2012 — 1,464 train / 1,449 val images (20 foreground classes + background; void label = `255`) |
| **Input Resolution** | `256 × 256` (bilinear for RGB, nearest-neighbor for masks) |
| **Augmentations** | Synchronized `RandomHorizontalFlip(p=0.5)` on image-mask pairs + `ColorJitter(0.2, 0.2, 0.2, 0.05)` on RGB + ImageNet normalization |
| **Loss Function** | Combined Loss: `0.5 × CrossEntropyLoss + 0.5 × DiceLoss` (ignoring void index `255`) |
| **Optimizer & Scheduler** | `Adam` + `ReduceLROnPlateau(mode='max', patience=2, factor=0.5)` on validation mIoU |
| **Hardware & Precision** | Google Colab NVIDIA Tesla T4 GPU with FP16 AMP (`SEED = 42`, `batch_size = 16`) |

---

## Benchmark Results (PASCAL VOC 2012 Validation Set)

| Model & Strategy | Params (M) | Best Epoch | Train Time (s) | mIoU | Dice (F1) | Pixel Acc | Boundary F1 | Best Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepLabV3 (Progressive Unfreezing)** | 42.00 | 8 | 385.7 | **0.7104** | **0.8183** | **0.9317** | **0.7614** | 0.5515 |
| DeepLabV3 (Feature Extraction) | 42.00 | 6 | **229.5** | 0.6933 | 0.8069 | 0.9245 | 0.7549 | **0.4777** |
| DeepLabV3 (Full Fine-Tuning) | 42.00 | 8 | 442.7 | 0.5706 | 0.7004 | 0.8866 | 0.7357 | 1.0252 |
| UNet (ResNet-34, Full Fine-Tuning) | **24.44** | 8 | 249.8 | 0.4466 | 0.5664 | 0.8739 | 0.6324 | 0.6573 |

### Key Takeaways
1. **Progressive Unfreezing leads across every metric** (`0.7104` mIoU, `0.8183` Dice, `93.17%` Pixel Acc, `0.7614` Boundary F1). Stabilizing the new 21-class head for 3 frozen epochs before unfreezing the ResNet-50 backbone at Epoch 4 (`lr=1e-5`) produced an immediate **+2.66% jump in Boundary F1** (`0.7286 → 0.7552`).
2. **Feature Extraction delivers the best speed-accuracy trade-off**, finishing in `229.5 s` (40.5% faster than Progressive Unfreezing) while reaching `0.6933` mIoU.
3. **Grad-CAM & Pixel Error Analysis** (`backbone.layer4`) confirm strong localization on foreground interiors (only `1.6%–2.7%` total pixel error), with remaining errors concentrated along thin contours and occluded edges.

---

## Visualizations

### Training & Validation Curves
![Training and Validation Loss & mIoU Curves](assets/loss_and_miou_curves.png)

### Metrics Comparison
![Metrics Comparison Bar Chart](assets/metrics_bar_chart.png)

### Qualitative Segmentation Comparison
![Qualitative Segmentation Comparison](assets/segmentation_comparison.png)

### Grad-CAM & Pixel Error Analysis
![Grad-CAM Error Analysis](assets/gradcam_error_analysis.png)

---

## How to Reproduce

1. Open `notebooks/Experiment_4_Semantic_Segmentation_2.ipynb` in **Google Colab** (select `Runtime → Change runtime type → T4 GPU`).
2. Or run locally after installing dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run all cells (`SEED = 42` is set for reproducibility; set `FAST_MODE = False` for the full PASCAL VOC 2012 split).
