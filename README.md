# Multi-Model Plant Disease Classification & Explainable AI

This repository contains the training, evaluation, and Explainable AI (XAI) used for our 22-class plant disease classification study, including both standard-resolution experiments and high-resolution (`1024×1024`) FP16 mixed-precision runs.

## Overview

- **Dataset:** A Database of Leaf Images: Practice towards Plant Conservation with Plant Pathology (by Chouhan et al. on Mendeley Data), containing 4,502 RGB leaf images across 22 classes (https://doi.org/10.17632/hb74ynkjcn.5)
- **Task:** 22-class image classification on the dataset using an **80/20** reproducible train/test split (`SEED = 42`).
- **Architectures Evaluated:**
  - `AlexNet`, `VGG16`, `InceptionV3`, `EfficientNet_B0`, `ResNeXt101` (`resnext101_32x8d`), and `YOLOv8_cls` (`yolov8n-cls.pt`)

- **Experimental Regimes:**
  - **Standard Pipeline:** `50` epochs, Adam (`lr = 1e-4`), `CosineAnnealingLR`, batch size `32`, image size `224`.
  - **Scaled High-Resolution Pipeline:** `1024×1024` input resolution with FP16 mixed precision and batch size `8`.

- **Explainable AI (Generated Every 10 Epochs):**
  - **Grad-CAM**
  - **LIME**
  - **SHAP**
  - **XAI Ensemble:** Normalized average of Grad-CAM, SHAP, and LIME attribution maps

## Setup & Requirements

1. Create your environment and install the required dependencies (PyTorch with CUDA support is recommended for GPU/HPC runs).
2. Adjust and prepare dataset paths at the top of the script as needed.
3. Run training & evaluation.
4. Resuming & Reloading Completed Runs:
  - PyTorch models save `<Model>_resume.pth` each epoch and delete it upon completion, allowing interrupted runs to resume from the next epoch.
  - Completed models are logged in `Classification Results/completed_models.txt`. Re-running the script reloads saved best weights/checkpoints to recompute test metrics and compile the final summary without retraining finished models.
5. All outputs are written under `Classification Results/`.
