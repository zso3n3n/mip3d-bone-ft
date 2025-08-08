# MedImageParse-3d Bone Finetuning

A fine-tuning pipeline for MedImageParse3D focused on bone segmentation in medical imaging, specifically targeting knee, shoulder, and hip joint regions from TotalSegmentator data.

## Overview

This repository implements a data preprocessing and model fine-tuning pipeline for 3D medical image segmentation. The project leverages the MedImageParse3D model and creates specialized datasets from TotalSegmentator v2.01 data to improve bone segmentation performance for specific anatomical regions.

![Sample](docs/viewer_image.png)

## Purpose

- **Data Preprocessing**: Extract and filter TotalSegmentator data to focus on knee, shoulder, and hip joints
- **Model Fine-tuning**: Adapt the pre-trained MedImageParse3D model for improved bone segmentation
- **Azure ML Integration**: Utilize Azure Machine Learning for scalable data processing and model training
- **Reproducible Pipeline**: Provide automated scripts for end-to-end processing

## Repository Structure

```
mip3d-bone-ft/
├── README.md
├── LICENSE.md
├── Makefile
├── .env                                # You need to populate this
├── envs/
│   ├── data_prep_env.yaml              # Azure ML environment for preprocessing
│   ├── finetune_env.yaml               # AzureML Finetuning environment
│   └── local_conda.yaml                # Local development environment
├── model/
│   └── MedImageParse3D/...             # Base model
├── scripts/
│   ├── ...                             # Makefile support
│   └── view_nii.py                     # Nifti 3D image viewer
├── src/
│   ├── data_prep/                      # Initial data prep job source code
│   └── finetune/                       # Finetune job source code
```

## Getting Started

### Prerequisites

- Azure CLI installed and configured
- Access to an Azure Machine Learning workspace (including Storage Data Contributor Role enabled)
- AzureML GPU compute cluster w/ managed identity (preferably A100 or better)
- Python 3.9+ with conda/pip

### Environment Setup

1. **Setup local conda virtual env**:
```bash
# Create and activate the local development environment
conda env create -f envs/local_conda.yaml
conda activate mip3d-bone-ft-local
```

## Data Processing Pipeline

> **Note:** The provided `Makefile` is designed to help speed up common operations. However, the make commands call scripts that may require adjustment depending on your environment (e.g., Python/conda path, Azure CLI login, or storage access). Review and tweak the scripts or Makefile targets as needed for your setup.

#### Entire data preprocessing flow

```bash
make download-data

make upload-data

make preprocess

make download-model

make upload-model
```

### Data Processing Details

The preprocessing pipeline (`parallel_extract_ksh.py`) performs the following operations:

1. **Data Extraction**: Processes TotalSegmentator v2.01 zip files containing CT scans and individual bone segmentations
2. **Joint Grouping**: Combines related bones into anatomical joint regions:
   - **Knee**: femur, tibia, patella (left/right)
   - **Shoulder**: humerus, scapula, clavicle (left/right)  
   - **Hip**: femur, hip bones, pelvis
3. **Output Structure**: Creates organized datasets with image/mask pairs for each joint type

## Finetuning

#### Step 1: Setup
- Edit `src/finetune/config.yaml` to set your desired finetuning parameters (e.g., learning rate, batch size, epochs, data paths, etc.).
- Edit `src/finetune/ft_job.yaml` to configure AzureML job parameters (e.g., compute target, environment, input/output datasets, and job name).

#### Step 2: Run Job
```bash
make finetune
```


## Azure ML Integration

The project uses Azure Machine Learning for:
- **Scalable Processing**: Leverage cloud compute for large dataset processing
- **Environment Management**: Reproducible Python environments with specific dependencies
- **Data Asset Management**: Version-controlled datasets with automatic lineage tracking
- **Job Orchestration**: Automated pipeline execution with monitoring and logging

## File Formats

- **Input**: TotalSegmentator v2.01 format (CT scans + individual bone segmentations)
- **Output**: NIfTI format (.nii.gz) with paired CT images and binary joint masks
- **Naming Convention**: `{subject_id}_image.nii.gz` and `{subject_id}_mask.nii.gz`

## Scripts

The `scripts/` directory contains utility scripts for local development and Azure ML integration:
- `create_data_env.sh`, `create_finetune_env.sh`: Set up conda environments for data prep and finetuning
- `download_data.sh`, `download_model.sh`: Download datasets and models
- `download_prediction_viewer_sample.sh`, `download_viewer_sample.sh`: Download sample data for local testing
- `finetune.sh`: Run model finetuning pipeline
- `preprocess.sh`: Run data preprocessing pipeline
- `upload_data_to_aml.sh`, `upload_model_to_aml.sh`: Upload data and models to Azure ML
- `view_nii.py`: Interactive NIfTI file viewer

## License

See `LICENSE.md` for license information.

## Acknowledgments

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for the comprehensive anatomical segmentation dataset
- [MedImageParse3D](https://github.com/microsoft/MedImageParse) for the foundation model