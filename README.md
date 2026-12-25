# Computer Vision and Media Information Processing (CVMIP) — Lab Experiments & Course Project 2026

![Institution](https://img.shields.io/badge/NUIST-PhD%20Coursework%202026-1B365D)
![Course](https://img.shields.io/badge/Course-CVMIP%20(2026--2027)-0A66C2)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO%20v5%2Fv8-111F68)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Baselines-F7931E?logo=scikitlearn&logoColor=white)
![Completed](https://img.shields.io/badge/Completed-5%20Labs%20%2B%20Course%20Project-2EA44F)

Official coursework repository for **Computer Vision and Media Information Processing (CVMIP)** at **Nanjing University of Information Science & Technology (NUIST)**, encompassing five progressive laboratory experiments (clustering, linear & KNN classification, CNN transfer learning, semantic segmentation, and real-time object detection) plus the capstone **Course Design Project (`DualBridge-MTL`)** on joint multi-task object detection and semantic segmentation.

---

## Author & Course Information

| Field | Details |
| :--- | :--- |
| **Author** | **Abdullah Al Rakib (杜广志)** |
| **Student ID** | `202651200012` |
| **Programme** | PhD in Computer Application Technology (2026 Cohort) |
| **Institution** | Nanjing University of Information Science & Technology (NUIST), Nanjing, China |
| **Course** | *Computer Vision and Media Information Processing (CVMIP)* — Academic Year 2026–2027 |
| **Contact** | `202651200012@nuist.edu.cn` · `rakib.nuist@gmail.com` |

---

## Coursework Index (Experiments 1–5 & Course Design Project)

| # | Module | Core Methods & Architectures | Dataset(s) | Key Benchmark Result | Artifacts |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | [**Experiment 1: k-means Clustering**](Experiment_1_KMeans_Clustering/) | From-scratch k-means ($K=3$), exhaustive $K!=6$ label-permutation accuracy | Iris (150 samples, 4 features) | **~89.33%** clustering accuracy (100% purity on *Iris setosa*) | [Notebook](Experiment_1_KMeans_Clustering/Experiment_1_k_means_Clustering.ipynb) · [PDF](Experiment_1_KMeans_Clustering/Experiment-1_k-means.pdf) |
| **2** | [**Experiment 2: Image Classification with Linear Classifiers**](Experiment_2_Linear_Classifiers/) | Nearest Neighbor (1-NN), KNN, Softmax Linear Classifier, Cross-Validation | MNIST (70k), Iris (150) | Hyperparameter-tuned KNN & Softmax classifiers + confusion analysis | [Notebook](Experiment_2_Linear_Classifiers/Experiment_2_Image_Classification.ipynb) · [PDF](Experiment_2_Linear_Classifiers/Experiment-2%20Image%20Classification%20with%20Linear%20Classifiers.pdf) |
| **3** | [**Experiment 3: Image Classification with Deep CNNs**](Experiment_3_CNN_Transfer_Learning/) | VGG-16 & ResNet-50 Transfer Learning (Feature Extraction vs. Full Fine-Tuning) | CIFAR-10 (45k / 5k / 10k) | **95.51%** Test Top-1 Accuracy (ResNet-50 Full Fine-Tuning) | [Notebook](Experiment_3_CNN_Transfer_Learning/Experiment_3_Image_Classification_CNN.2.ipynb) · [PDF](Experiment_3_CNN_Transfer_Learning/Experiment-3%20Image%20Classification%20with%20CNN.pdf) |
| **4** | [**Experiment 4: Semantic Segmentation with Deep Learning**](Experiment_4_Semantic_Segmentation/) | DeepLabV3-ResNet50 & UNet-ResNet34, CE + Dice Loss, Progressive Unfreezing, Grad-CAM | PASCAL VOC 2012 (21 classes) | **0.7104 mIoU** · **0.8183 Dice** · **93.17% Pixel Acc** (DeepLabV3 Progressive) | [README](Experiment_4_Semantic_Segmentation/README.md) · [Notebook](Experiment_4_Semantic_Segmentation/notebooks/Experiment_4_Semantic_Segmentation_2.ipynb) · [PDF](Experiment_4_Semantic_Segmentation/reports/Experiment_4_Semantic_Segmentation_Report.pdf) |
| **5** | [**Experiment 5: Real-Time Object Detection with YOLO & Faster R-CNN**](Experiment_5_Object_Detection/) | YOLOv5s, YOLOv8n, YOLOv8s vs. Two-Stage Faster R-CNN (ResNet50-FPN) | PASCAL VOC 2012 (11,540 images, 27,450 objects) | **0.7811 mAP@0.5** · **0.5966 mAP@0.5:0.95** @ **81.9 FPS** (YOLOv8s); **117.0 FPS** (YOLOv5s) | [README](Experiment_5_Object_Detection/README.md) · [Notebook](Experiment_5_Object_Detection/notebooks/Experiment_5_Object_Detection_YOLO.ipynb) · [PDF](Experiment_5_Object_Detection/reports/Experiment_5_Report_%28202651200012%29.pdf) |
| **★** | [**Course Design Project: DualBridge-MTL (Joint Detection & Segmentation)**](Final_Project_CV_MultiTask_VOC2012/) | Shared ResNet-34 + MTLoRA Adapters + Prob-Bi-CTFF + Dual `DetBox↔SegMask` Refiners + Stage-Wise `Aligned-DB-MTL` | PASCAL VOC 2012 4-Class Vehicles (`car`, `bus`, `motorbike`, `train`) | **79.38% mAP@0.50** · **58.26% mAP@0.75** (`+7.58%`) · **84.16% mIoU4** · **59.1 FPS** (`24.76M` params) | [README](Final_Project_CV_MultiTask_VOC2012/README.md) · [Report PDF](Final_Project_CV_MultiTask_VOC2012/report/DualBridge_MTL_Course_Design_Report.pdf) · [Slides PPTX](Final_Project_CV_MultiTask_VOC2012/presentation/DualBridge_MTL_Presentation.pptx) |

---

## Repository Structure

```text
CVMIP_Experiments_2026/
├── README.md
├── Experiment_1_KMeans_Clustering/
│   ├── Experiment_1_k_means_Clustering.ipynb
│   ├── Experiment-1_k-means.pdf
│   └── Iris.mat
├── Experiment_2_Linear_Classifiers/
│   ├── Experiment_2_Image_Classification.ipynb
│   └── Experiment-2 Image Classification with Linear Classifiers.pdf
├── Experiment_3_CNN_Transfer_Learning/
│   ├── Experiment_3_Image_Classification_CNN.2.ipynb
│   └── Experiment-3 Image Classification with CNN.pdf
├── Experiment_4_Semantic_Segmentation/
│   ├── README.md
│   ├── requirements.txt
│   ├── assets/                 # Loss/mIoU curves, metric bars, qualitative masks, Grad-CAM maps
│   ├── notebooks/              # Executed Colab notebook (UNet & DeepLabV3)
│   ├── reports/                # Formatted PDF & editable DOCX lab reports
│   └── results/                # Structured CSV & JSON benchmark exports
├── Experiment_5_Object_Detection/
│   ├── README.md
│   ├── requirements.txt
│   ├── .gitignore
│   ├── assets/                 # Dataset stats, training curves, speed-accuracy trade-off, detection grid
│   ├── notebooks/              # Executed Colab notebook (YOLOv5s, YOLOv8n/s & Faster R-CNN)
│   ├── reports/                # Formatted PDF & editable DOCX lab reports
│   └── results/                # Benchmark table, 20-class AP@0.5 CSV, & full JSON logs
└── Final_Project_CV_MultiTask_VOC2012/
    ├── README.md               # Full DualBridge-MTL documentation, ablations & reproduction guide
    ├── requirements.txt
    ├── .gitignore
    ├── configs/                # 11 YAML configs (4 canonical modes + 6 ablations)
    ├── manifests/              # Frozen 340 train / 320 val VOC 2012 4-class split manifest
    ├── src/                    # Modular PyTorch package (data, models, losses, metrics, engine, utils)
    ├── scripts/                # Download, verify, train, evaluate, benchmark & plotting CLIs
    ├── tests/                  # 8 unit tests covering data pipeline, models, losses & VOC metrics
    ├── report/                 # Camera-ready 9-page LaTeX & PDF Course Design Report
    ├── presentation/           # 12-slide 16:9 widescreen presentation deck (.pptx)
    └── outputs/                # Publication PNG/PDF figures, epoch JSON logs & quantitative tables
```

---

## Featured Benchmarks & Visual Highlights

### Course Design Project — DualBridge-MTL (Shared-Backbone Detection + Segmentation)

| Model | Params (M) | GFLOPs (320²) | Batch-1 FPS | mAP@0.50 | **mAP@0.75** | **mIoU 4-fg** | mIoU 5-all | **MTL Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Detection Only (`P2–P5 + QFL`) | 22.60 | 27.86 | 116.1 | 77.52% | 51.54% | — | — | — |
| Segmentation Only (`PPM-UNet + C1`) | 22.98 | 26.38 | 127.2 | — | — | 83.37% | 85.78% | — |
| Separate Det + Seg (2 Models) | 45.58 | 54.24 | 60.7 | 77.52% | 51.54% | 83.37% | 85.78% | 80.45% |
| Joint Baseline (Hard Sharing, Static 1:1) | 24.29 | 39.28 | 85.2 | 77.88% | 50.68% | 83.23% | 85.60% | 80.56% |
| **DualBridge-MTL (Ours — Canonical)** | **24.76** | **40.51** | **59.1** | **79.38%** (`+1.50%`) | **58.26%** (`+7.58%`) | **84.16%** (`+0.93%`) | **86.40%** | **81.77%** |

> See full 10-model ablation study, gradient conflict analysis, LaTeX/PDF report, and reproduction scripts in [`Final_Project_CV_MultiTask_VOC2012/README.md`](Final_Project_CV_MultiTask_VOC2012/README.md).

![DualBridge-MTL Architecture](Final_Project_CV_MultiTask_VOC2012/outputs/figures/fig0_architecture_diagram.png)

### Experiment 5 — Real-Time Object Detection (PASCAL VOC 2012)

| Model | Paradigm | Params (M) | Size (MB) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (ms) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8s** | Single-Stage | 11.14 | 21.46 | **0.7985** | 0.7119 | **0.7811** | **0.5966** | 12.21 | 81.9 |
| **YOLOv5s** (`yolov5su`) | Single-Stage | 9.13 | 17.64 | 0.7881 | 0.6984 | 0.7692 | 0.5735 | **8.55** | **117.0** |
| **YOLOv8n** | Single-Stage | **3.14** | **6.18** | 0.7755 | 0.6790 | 0.7494 | 0.5611 | 9.96 | 100.4 |
| **Faster R-CNN (ResNet50-FPN)** | Two-Stage | 41.40 | 158.43 | 0.5831 | **0.7963** | 0.7349 | 0.4647 | 46.23 | 21.6 |

> See full analysis, per-class AP@0.5 table, and training logs in [`Experiment_5_Object_Detection/README.md`](Experiment_5_Object_Detection/README.md).

![Experiment 5 Speed-Accuracy Trade-off](Experiment_5_Object_Detection/assets/speed_accuracy_tradeoff.png)

### Experiment 4 — Semantic Segmentation (PASCAL VOC 2012)

| Model & Transfer Strategy | Params (M) | mIoU | Dice (F1) | Pixel Acc | Boundary F1 | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepLabV3-ResNet50 (Progressive Unfreezing)** | 42.00 | **0.7104** | **0.8183** | **0.9317** | **0.7614** | 385.7 |
| DeepLabV3-ResNet50 (Feature Extraction) | 42.00 | 0.6933 | 0.8069 | 0.9245 | 0.7549 | **229.5** |
| DeepLabV3-ResNet50 (Full Fine-Tuning) | 42.00 | 0.5706 | 0.7004 | 0.8866 | 0.7357 | 442.7 |
| UNet-ResNet34 (Full Fine-Tuning) | **24.44** | 0.4466 | 0.5664 | 0.8739 | 0.6324 | 249.8 |

> See full methodology, Grad-CAM error analysis, and plots in [`Experiment_4_Semantic_Segmentation/README.md`](Experiment_4_Semantic_Segmentation/README.md).

---

## Reproducibility & Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rakibnuist/CVMIP_Experiments_2026.git
   cd CVMIP_Experiments_2026
   ```

2. **Install dependencies for the target module:**
   ```bash
   # Course Design Project (DualBridge-MTL)
   cd Final_Project_CV_MultiTask_VOC2012
   pip install -r requirements.txt
   python -m unittest discover -s tests -v

   # Or Experiment 5 (YOLO & Faster R-CNN)
   cd ../Experiment_5_Object_Detection
   pip install -r requirements.txt
   ```

3. **Run Notebooks in Google Colab (Experiments 1–5):**
   - Open any `.ipynb` notebook in **Google Colab** (`Runtime → Change runtime type → NVIDIA T4 GPU` for Experiments 3–5).
   - All deep learning modules enforce deterministic seeding (`SEED = 42`) and export structured metrics, plots, and logs.

---

## Notes on Large Assets

Raw datasets (PASCAL VOC 2012, CIFAR-10, MNIST) and trained model checkpoints (`*.pt`, `*.pth`, `*.onnx`) are excluded via `.gitignore` and downloaded/reproduced automatically by the provided scripts and notebooks. All executed notebook outputs, modular source code, unit tests, quantitative tables, publication-ready plots, presentation slides, and formal PDF/LaTeX reports are preserved directly in this repository.
