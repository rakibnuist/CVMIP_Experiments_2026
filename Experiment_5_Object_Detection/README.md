# Experiment 5: Real-Time Object Detection with YOLO (YOLOv5s, YOLOv8n/s & Faster R-CNN)

![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.254-111F68)
![Dataset](https://img.shields.io/badge/Dataset-PASCAL%20VOC%202012-1B365D)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)
![Resolution](https://img.shields.io/badge/Input-512%C3%97512-0A66C2)

Benchmarking single-stage YOLO object detectors (**YOLOv5s**, **YOLOv8n**, **YOLOv8s**) against a two-stage **Faster R-CNN (ResNet50-FPN)** baseline on the full **PASCAL VOC 2012** detection dataset (`11,540` images, `27,450` non-difficult objects across 20 classes) across detection accuracy, per-class AP@0.5, single-image GPU latency, real-time FPS, and checkpoint footprint.

- **Author:** Abdullah Al Rakib (杜广志) — PhD Researcher (2026 Cohort)
- **Student ID:** `202651200012`
- **Institution:** Nanjing University of Information Science & Technology (NUIST)
- **Programme:** PhD in Computer Application Technology
- **Course:** Computer Vision and Media Information Processing (CVMIP)
- **Repository:** [rakibnuist/CVMIP_Experiments_2026](https://github.com/rakibnuist/CVMIP_Experiments_2026)

---

## Repository Structure

```text
Experiment_5_Object_Detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Experiment_5_Object_Detection_YOLO.ipynb   # Executed Colab notebook (all 17 cells w/ outputs)
├── reports/
│   ├── Experiment_5_Report_(202651200012).docx    # Editable Word lab report
│   └── Experiment_5_Report_(202651200012).pdf     # Formatted PDF lab report
├── assets/
│   ├── voc_sample_grid.png                        # VOC 2012 ground-truth sample grid
│   ├── voc_class_distribution.png                 # Train vs. val class instance counts
│   ├── pretrained_yolo_inference.png              # Zero-shot COCO YOLOv8n inference
│   ├── training_curves.png                        # Box loss, Precision, mAP@0.5, mAP@0.5:0.95
│   ├── metrics_comparison.png                     # 4-metric bar chart comparison
│   ├── speed_accuracy_tradeoff.png                # FPS vs. mAP@0.5 (bubble = checkpoint MB)
│   ├── per_class_ap50.png                         # 20-class AP@0.5 horizontal comparison
│   └── detection_comparison_grid.png              # GT vs. YOLOv5s vs. YOLOv8s vs. Faster R-CNN
└── results/
    ├── results_table.csv                          # Final benchmark summary
    ├── per_class_ap50.csv                         # Per-class AP@0.5 across all 20 classes
    └── results_summary.json                       # Full epoch histories, dataset & env metadata
```

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Dataset** | PASCAL VOC 2012 Detection Split — `5,717` train / `5,823` val (`11,540` images, 20 object classes) |
| **Annotation Protocol** | Standard VOC protocol excluding `difficult=1` instances (`13,609` train + `13,841` val = `27,450` objects kept; `2,165` train / `1,946` val skipped) |
| **Input Resolution** | `512 × 512` |
| **Single-Stage Models** | `YOLOv5s` (`yolov5su.pt`, anchor-free Ultralytics v5u), `YOLOv8n`, `YOLOv8s` — `10 epochs`, `batch_size = 32` |
| **Two-Stage Baseline** | `Faster R-CNN (ResNet50-FPN)` (Torchvision) — `3 epochs`, `batch_size = 8` |
| **Software Stack** | Python `3.13.18`, PyTorch `2.14.1+cu130`, Torchvision `0.29.1+cu130`, Ultralytics `8.4.254` |
| **Hardware & Reproducibility** | Google Colab NVIDIA Tesla T4 GPU (`SEED = 42`, `FAST_MODE = False`) |

---

## Benchmark Results (PASCAL VOC 2012 Validation Set)

| Model | Architecture | Params (M) | Size (MB) | Best Epoch | Train Time (s) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (ms) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8s** | Single-Stage (YOLO) | 11.14 | 21.46 | 10 | 937.0 | **0.7985** | 0.7119 | **0.7811** | **0.5966** | 12.21 | 81.9 |
| **YOLOv5s** (`yolov5su.pt`) | Single-Stage (YOLO) | 9.13 | 17.64 | 10 | 937.0 | 0.7881 | 0.6984 | 0.7692 | 0.5735 | **8.55** | **117.0** |
| **YOLOv8n** | Single-Stage (YOLO) | **3.14** | **6.18** | 10 | **840.7** | 0.7755 | 0.6790 | 0.7494 | 0.5611 | 9.96 | 100.4 |
| **Faster R-CNN (ResNet50-FPN)** | Two-Stage (RPN + RoI) | 41.40 | 158.43 | 3 | 1564.7 | 0.5831 | **0.7963** | 0.7349 | 0.4647 | 46.23 | 21.6 |

### Key Findings

1. **YOLOv8s leads on overall accuracy and tight localization** (`0.7811` mAP@0.5, `0.5966` mAP@0.5:0.95, `0.7985` Precision), outperforming Faster R-CNN by **+0.0462 mAP@0.5** and **+0.1319 mAP@0.5:0.95** while running **3.79× faster** (`81.9` vs. `21.6` FPS) with a **7.38× smaller checkpoint** (`21.46` vs. `158.43` MB).
2. **YOLOv5s achieves peak wall-clock throughput** at **117.0 FPS** (`8.55 ms` single-image eager PyTorch latency) while retaining `0.7692` mAP@0.5, whereas **YOLOv8n** provides an ultra-compact edge footprint of **6.18 MB** (`3.14 M` parameters) at **100.4 FPS** (`0.7494` mAP@0.5).
3. **Faster R-CNN leads on Recall (`0.7963`)** due to dense Region Proposal Network (RPN) coverage of small and occluded objects, but suffers from lower Precision (`0.5831`) from overlapping false positives and falls below the 30 FPS real-time threshold (**21.6 FPS**).
4. **Per-Class Performance:** Large, well-structured classes (`person`: `0.8915`, `cat`: `0.8855`, `train`: `0.8830`, `bus`: `0.8759` on YOLOv8s) reach near-0.90 AP@0.5, while small, cluttered, or frequently occluded indoor/water classes (`pottedplant`: `0.5710`, `boat`: `0.6235`, `diningtable`: `0.6379`) remain the primary bottlenecks across all four detectors.

<details>
<summary><strong>Expand Per-Class AP@0.5 Breakdown (All 20 PASCAL VOC 2012 Classes)</strong></summary>

| Class | YOLOv5s | YOLOv8n | YOLOv8s | Faster R-CNN (ResNet50-FPN) |
| :--- | :---: | :---: | :---: | :---: |
| aeroplane | 0.8567 | 0.8439 | 0.8427 | **0.8572** |
| bicycle | **0.8290** | 0.8045 | 0.8260 | 0.7792 |
| bird | **0.7935** | 0.7458 | 0.7801 | 0.7675 |
| boat | 0.6073 | 0.5649 | **0.6235** | 0.5864 |
| bottle | 0.6654 | 0.6360 | **0.6809** | 0.6249 |
| bus | 0.8699 | 0.8586 | **0.8759** | 0.8488 |
| car | 0.8218 | 0.8124 | **0.8438** | 0.8098 |
| cat | 0.8818 | 0.8720 | **0.8855** | 0.8380 |
| chair | 0.6493 | 0.6199 | **0.6546** | 0.5474 |
| cow | 0.7514 | 0.7380 | **0.7881** | 0.7057 |
| diningtable | 0.6235 | 0.6075 | **0.6379** | 0.5367 |
| dog | 0.8260 | 0.8261 | **0.8379** | 0.8314 |
| horse | 0.8495 | 0.8427 | **0.8570** | 0.7951 |
| motorbike | 0.8463 | 0.8155 | **0.8487** | 0.8201 |
| person | 0.8866 | 0.8800 | **0.8915** | 0.8705 |
| pottedplant | 0.5392 | 0.5062 | **0.5710** | 0.5001 |
| sheep | 0.7813 | 0.7565 | **0.8043** | 0.7745 |
| sofa | 0.6738 | 0.6639 | **0.7250** | 0.6234 |
| train | 0.8816 | 0.8664 | **0.8830** | 0.8523 |
| tvmonitor | 0.7502 | 0.7281 | **0.7636** | 0.7288 |

</details>

---

## Visualizations

### Training & Validation Curves
![YOLO Training Curves](assets/training_curves.png)

### Metrics Comparison
![Metrics Comparison](assets/metrics_comparison.png)

### Speed–Accuracy Trade-off (NVIDIA T4 GPU)
![Speed-Accuracy Trade-off](assets/speed_accuracy_tradeoff.png)

### Per-Class AP@0.5 Breakdown
![Per-Class AP@0.5](assets/per_class_ap50.png)

### Qualitative Detection Comparison
![Qualitative Detection Comparison](assets/detection_comparison_grid.png)

<details>
<summary><strong>Additional Figures: Dataset Distribution, Ground-Truth Samples & Zero-Shot Pretrained Inference</strong></summary>

#### PASCAL VOC 2012 Class Distribution
![VOC Class Distribution](assets/voc_class_distribution.png)

#### Ground-Truth Sample Grid
![VOC Sample Grid](assets/voc_sample_grid.png)

#### Zero-Shot COCO-Pretrained YOLOv8n Inference
![Pretrained YOLO Inference](assets/pretrained_yolo_inference.png)

</details>

---

## Reports & Data Exports

- **PDF Lab Report:** [`reports/Experiment_5_Report_(202651200012).pdf`](reports/Experiment_5_Report_%28202651200012%29.pdf)
- **Editable Word Report:** [`reports/Experiment_5_Report_(202651200012).docx`](reports/Experiment_5_Report_%28202651200012%29.docx)
- **Executed Notebook:** [`notebooks/Experiment_5_Object_Detection_YOLO.ipynb`](notebooks/Experiment_5_Object_Detection_YOLO.ipynb)
- **Machine-Readable Metrics:** [`results/results_table.csv`](results/results_table.csv) · [`results/per_class_ap50.csv`](results/per_class_ap50.csv) · [`results/results_summary.json`](results/results_summary.json)

---

## How to Reproduce

1. **Google Colab (Recommended):** Open [`notebooks/Experiment_5_Object_Detection_YOLO.ipynb`](notebooks/Experiment_5_Object_Detection_YOLO.ipynb) in Google Colab and select `Runtime → Change runtime type → T4 GPU`.
2. **Local Execution:**
   ```bash
   pip install -r requirements.txt
   jupyter notebook notebooks/Experiment_5_Object_Detection_YOLO.ipynb
   ```
3. Run all cells (`SEED = 42`, `FAST_MODE = False` reproduces the full 11,540-image PASCAL VOC 2012 benchmark).
