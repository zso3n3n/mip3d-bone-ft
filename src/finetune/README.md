# MedImageParse3D Bone Segmentation Fine-tuning Pipeline

This directory contains the complete fine-tuning pipeline for adapting MedImageParse3D to bone segmentation on the TotalSegmentator KSH (Knee, Shoulder, Hip) dataset.

## Overview

The pipeline fine-tunes the pre-trained MedImageParse3D model for multi-class bone segmentation using:
- **Multi-node FSDP training** on 2 nodes with 4 A100 GPUs each (8 GPUs total)
- **TotalSegmentator KSH dataset** with 17 bone classes
- **Text-guided segmentation** using bone names as prompts
- **AzureML CLI** for job submission and management

## Architecture

### Model Components
- **Backbone**: FocalNet for 3D feature extraction
- **Segmentation Head**: MaskFormer-based transformer decoder
- **Text Encoder**: Language model for processing bone name prompts
- **New Components**: Bone classifier and object existence detector

### Target Bones (17 classes)
- **Hip**: femur left/right, hip left/right, sacrum
- **Knee**: tibia left/right, fibula left/right, patella left/right
- **Shoulder**: humerus left/right, scapula left/right, clavicle left/right

### Training Strategy
- **FSDP (Fully Sharded Data Parallel)** for efficient multi-GPU training
- **Mixed precision (FP16)** for memory efficiency
- **Gradient accumulation** for larger effective batch sizes
- **Different learning rates** for different model components
- **Combo loss** (Dice + Focal + Tversky) for handling class imbalance

## Files Description

| File | Description |
|------|-------------|
| `ft_job.yaml` | AzureML job configuration (CLI format) |
| `config.yaml` | Training hyperparameters and settings |
| `train.py` | Main training script with distributed setup |
| `trainer.py` | Training loop with FSDP support |
| `model.py` | Fine-tuned model class extending base MedImageParse3D |
| `dataset.py` | Dataset class for TotalSegmentator KSH data |
| `losses.py` | Loss functions (Dice, Focal, Tversky, Combo) |
| `metrics.py` | Evaluation metrics (Dice, IoU, Sensitivity, Specificity) |
| `inference.py` | Inference script for trained models |
| `evaluate.py` | Comprehensive evaluation with visualizations |

## Environment

The training environment is defined in `/envs/finetune_env.yaml` and includes:
- PyTorch 1.12 with CUDA 11.6
- Detectron2 for backbone components
- Medical imaging libraries (nibabel, scikit-image)
- Distributed training support
- Logging and visualization tools

## Data Format

Expected input data structure:
```
/dataset-path/
├── s0000/
│   ├── image.nii.gz                 # CT scan
│   ├── femur_left_mask.nii.gz      # Individual bone masks
│   ├── femur_right_mask.nii.gz
│   └── ...
├── s0001/
│   ├── image.nii.gz
│   └── ...
```

Text prompts are automatically generated from mask filenames (e.g., "femur_left" → "femur left").
