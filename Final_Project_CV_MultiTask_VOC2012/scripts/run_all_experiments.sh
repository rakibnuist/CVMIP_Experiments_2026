#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== [1/8] Core Mode 1: Detection Only (P2-P5 + QFL + EMA) ==="
"${PYTHON_BIN}" scripts/train.py --config configs/det_only.yaml

echo "=== [2/8] Core Mode 2: Segmentation Only (PPM-UNet + C1 + EMA) ==="
"${PYTHON_BIN}" scripts/train.py --config configs/seg_only.yaml

echo "=== [3/8] Core Mode 3: Joint Baseline (Hard Sharing, Static 1:1) ==="
"${PYTHON_BIN}" scripts/train.py --config configs/joint_baseline.yaml

echo "=== [4/8] Ablation A: + Global Smoothed DB-MTL Only ==="
"${PYTHON_BIN}" scripts/train.py --config configs/ablation_dbmtl.yaml

echo "=== [5/8] Ablation B: + Stage-Wise Aligned-DB-MTL Only ==="
"${PYTHON_BIN}" scripts/train.py --config configs/ablation_aligned_dbmtl.yaml

echo "=== [6/8] Ablation C: + Adapters & Prob-Bi-CTFF Only (Static 1:1) ==="
"${PYTHON_BIN}" scripts/train.py --config configs/ablation_arch.yaml

echo "=== [7/8] Ablation D: Stage-1 Bi-CTFF & Stage-2 ConvFC RoI Comparisons ==="
"${PYTHON_BIN}" scripts/train.py --config configs/joint_improved_v3.yaml
"${PYTHON_BIN}" scripts/train.py --config configs/joint_improved_v4.yaml
"${PYTHON_BIN}" scripts/train.py --config configs/ablation_dualbridge_dbmtl.yaml

echo "=== [8/8] Core Mode 4 (Canonical Proposed): DualBridge-MTL ==="
"${PYTHON_BIN}" scripts/train.py --config configs/dualbridge_mtl.yaml

echo "=== Generating Architecture Diagram, Tables, Figures & Uniform Compute Benchmark ==="
"${PYTHON_BIN}" scripts/plot_architecture_diagram.py
"${PYTHON_BIN}" scripts/evaluate_all.py --best-joint dualbridge_mtl
"${PYTHON_BIN}" scripts/benchmark_compute.py
