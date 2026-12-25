| Model | mAP@0.50 | **mAP@0.75** | `car` AP75 | `bus` AP75 | `moto` AP75 | `train` AP75 |
|---|---:|---:|---:|---:|---:|---:|
| Detection Only (P2–P5 + QFL) | 77.52% | **51.54%** | 38.04% | 61.94% | 41.58% | 64.59% |
| Joint Baseline (Hard Sharing) | 77.88% | **50.68%** | 35.84% | 64.02% | 44.73% | 58.14% |
| Ablation: + Stage-Wise Aligned-DB-MTL | 77.98% | **49.44%** | 37.31% | 61.61% | 42.31% | 56.54% |
| Ablation: Stage-1 Bi-CTFF + SegVerify | 79.99% | **51.95%** | 35.93% | 65.35% | 44.27% | 62.24% |
| Ablation: Stage-2 ConvFC RoI (518K) | 80.09% | **50.10%** | 35.22% | 67.10% | 38.87% | 59.21% |
| Ablation: DualBridge-MTL + Global DB-MTL | 79.14% | **55.13%** | 39.25% | 66.53% | 50.97% | 63.75% |
| DualBridge-MTL (Ours — Canonical) | 79.38% | **58.26%** | 40.65% | 69.89% | 51.45% | 71.05% |
