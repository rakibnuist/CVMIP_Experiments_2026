| Model | Params (M) | GFLOPs (320×320) | Batch-1 Latency (ms) | Batch-1 FPS | Batch-8 Throughput (FPS) |
|---|---:|---:|---:|---:|---:|
| Detection Only (P2–P5 + QFL) | 22.60 | 27.86 | 8.62 | 116.1 | 195.0 |
| Segmentation Only (PPM-UNet + C1) | 22.98 | 26.38 | 7.86 | 127.2 | 189.9 |
| Separate Det + Seg (2 Models) | 45.58 | 54.24 | 16.48 | 60.7 | 96.2 |
| Joint Baseline (Hard Sharing) | 24.29 | 39.28 | 11.73 | 85.2 | 125.0 |
| Ablation: +Stage-Wise Aligned-DB-MTL | 24.29 | 39.28 | 11.74 | 85.2 | 124.9 |
| Ablation: +Adapters & Prob-Bi-CTFF | 24.68 | 39.80 | 13.31 | 75.1 | 109.0 |
| Ablation: Stage-1 Bi-CTFF + SegVerify | 24.68 | 39.80 | 13.22 | 75.7 | 108.9 |
| Ablation: Stage-2 ConvFC RoI (518K) | 25.22 | 40.51 | 17.32 | 57.7 | 81.0 |
| DualBridge-MTL (Ours — Canonical) | 24.76 | 40.51 | 16.92 | 59.1 | 82.4 |
