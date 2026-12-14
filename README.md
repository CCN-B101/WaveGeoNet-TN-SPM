# WaveGeoNet & TN-SPM

Official PyTorch implementation of:

**Decoupling Topology from Boundary: Wavelet-Curvature Geometric Segmentation and Sub-Pixel Intensity-Profile Metrology for Concrete and Pavement Cracks**

*Xiaoning Chang — School of Information and Communication Engineering, Hainan University, Haikou, 570228, China*

---

## Overview

Prevailing vision-based crack inspection pipelines follow a **Mask-as-Metrology** paradigm that measures physical crack width directly from discrete binary segmentation masks via the Distance Transform Method (DTM). Because binary masks inherit annotation dilation bias and integer pixel quantization, a ±1 px boundary shift induces ~100 μm width drift under typical calibrations and causes severe distortion under cross-dataset transfer.

We address this coupling through a **tangent–normal dual-domain decoupling framework**:

- **Stage 1 — WaveGeoNet (Feature-Domain Geometric Segmentation):** Augments a ConvNeXt-Small encoder with a full-resolution Haar wavelet stem, semantic-gated Wavelet High–Low Frequency Decomposition (**WT-HLFD**), parabolic Curvature-Guided Dynamic Manifold Aggregation (**CG-DMA**), and a zero-initialized sub-pixel jitter **Boundary INR** head trained without explicit topological loss.
- **Stage 2 — TN-SPM (Image-Domain Sub-Pixel Metrology):** Uses the predicted binary mask strictly as a topological scaffold for pruned medial-axis arc length and 13×13 SVD normal estimation, while discarding outer mask edges and localizing physical crack walls directly on 5-line band-averaged cubic B-spline grayscale profiles via trough-anchored first-shoulder FWHM.

![Framework Overview](assets/framework.png)

---

## Key Results

### 1. Five-Seed Segmentation Performance (448 × 448, RTX A5000)

| Dataset | Test Images | mIoU (%) | Crack IoU (%) | Global F1 (%) | clDice (%) | HD95 (px) ↓ | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crack500** | 369 | 81.75 ± 0.19 | 66.15 ± 0.35 | 79.63 ± 0.25 | 82.93 ± 0.38 | 35.14 ± 2.38 | 46.99 FPS |
| **DeepCrack** | 54 | 91.15 ± 0.25 | 82.98 ± 0.48 | 90.70 ± 0.29 | 94.41 ± 0.26 | 3.16 ± 0.67 | 46.99 FPS |
| **CTC** | 260 | 96.14 ± 0.04 | 92.62 ± 0.08 | 96.17 ± 0.04 | 99.79 ± 0.02 | 1.19 ± 0.04 | 46.99 FPS |

### 2. Sub-Pixel Metrology & Mask-Boundary Decoupling

- **Optical PSF Concrete Phantoms (`w ∈ [1.5, 9.0]` px, mask bias `-1` to `+2` px):** TN-SPM reduces absolute width MAE by **85.2%** over DTM (`0.291 px` vs. `1.971 px`, `R² = 0.9776`), achieving `0.062–0.103 px` MAE under sharp optics (`σ_blur = 0.5 px`).
- **8-Architecture Cross-Model Decoupling:** Reduces `±1 px` morphological drift by **77.1%–96.5%** and collapses inter-model width standard deviation by **63.6%–94.1%** (`0.98 μm` on calibrated CTC at `37.8 μm/px`).
- **Bidirectional Zero-Shot Transfer (`Crack500 ↔ DeepCrack`):** Immunizes physical width against cross-dataset annotation-thickness shift (`+2.1%` vs. `+30.2%` for DTM).
- **Blinded Cross-Sectional Audit on CTC (`N = 19` valid sections):** Cuts discrepancy against blinded human wall picks by **67.0%** (`44.1 μm` vs. `133.6 μm` MAE).

---

## Repository Structure

```text
WaveGeoNet-TN-SPM/
├── assets/
│   └── framework.png                              # Dual-domain architecture overview
├── configs/
│   └── paths.py                                   # Configurable dataset & project paths
├── datasets/
│   └── crack_dataset.py                           # Unified dataset loader (Crack500 / DeepCrack / CTC)
├── models/
│   └── wavegeonet.py                              # WaveGeoNet (WT-HLFD, CG-DMA, Boundary INR)
├── utils/
│   └── physical_width.py                          # Deterministic TN-SPM sub-pixel metrology engine
├── scripts/
│   ├── train_wavegeonet.py                        # Multi-seed training with Lovász-Hinge + deep supervision
│   ├── eval_wavegeonet.py                         # Unified segmentation & topology evaluation
│   ├── eval_path2_all3.py                         # Real-world TN-SPM vs. DTM perturbation evaluation
│   ├── exp3_synthetic_phantom_and_sensitivity.py  # Optical PSF phantom benchmark & TN-SPM ablation
│   ├── exp5_train_cgdma_dissect.py                # Dual-dataset architectural & CG-DMA ablation training
│   ├── exp5_eval_ablation_all.py                  # Multi-seed ablation evaluation & profiling
│   └── exp5_ablation_zeroshot.py                  # Zero-shot ablation transfer evaluation
├── tests/
│   └── test_model.py                              # Forward-pass & shape unit test
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
conda create -n wavegeonet python=3.10 -y
conda activate wavegeonet
pip install -r requirements.txt
```

Verify the model forward pass:

```bash
PYTHONPATH=. python tests/test_model.py
```

---

## Dataset Preparation

Place datasets under `./data/` (or set `export WAVEGEONET_DATA_ROOT=/path/to/data`):

```text
data/
├── Crack500/   # train_img, train_lab, val_img, val_lab, test_img, test_lab
├── DeepCrack/  # train_img, train_lab, val_img, val_lab, test_img, test_lab
└── CTC/        # train_img, train_lab, val_img, val_lab, test_img, test_lab
```

- **Crack500** and **DeepCrack** are available from their respective public repositories.
- **CTC** (Concrete Tensile-Crack, calibrated at `37.8 μm/px`) is accessible via the MDSSegNet repository ([CCN-B101/MDSSegNet](https://github.com/CCN-B101/MDSSegNet)).

---

## Training & Evaluation

### 1. Train WaveGeoNet
```bash
PYTHONPATH=. python scripts/train_wavegeonet.py --dataset Crack500 --seed 0 --epochs 80
```

### 2. Evaluate Segmentation & Topology (mIoU, Crack IoU, F1, clDice, HD95)
```bash
PYTHONPATH=. python scripts/eval_wavegeonet.py --dataset Crack500 --ckpt checkpoints/Crack500_seed0_best.pth
```

### 3. Run TN-SPM Sub-Pixel Metrology & ±1 px Perturbation Invariance
```bash
PYTHONPATH=. python scripts/eval_path2_all3.py
```

### 4. Run Analytical Optical PSF Synthetic Phantom & Sensitivity Benchmark
```bash
PYTHONPATH=. python scripts/exp3_synthetic_phantom_and_sensitivity.py
```

---

## Pretrained Weights

Pretrained checkpoints (`Crack500`, `DeepCrack`, `CTC`, 5 seeds) will be uploaded to GitHub Releases upon publication.

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{chang2026wavegeonet,
  title   = {Decoupling Topology from Boundary: Wavelet-Curvature Geometric Segmentation and Sub-Pixel Intensity-Profile Metrology for Concrete and Pavement Cracks},
  author  = {Chang, Xiaoning},
  journal = {Automation in Construction},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
