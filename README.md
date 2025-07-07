# MedImageParse-3d Bone Finetuning

A fine-tuning pipeline for MedImageParse3D focused on bone segmentation in medical imaging, specifically targeting knee, shoulder, and hip joint regions from TotalSegmentator data.

## Overview

This repository implements a data preprocessing and model fine-tuning pipeline for 3D medical image segmentation. The project leverages the MedImageParse3D model and creates specialized datasets from TotalSegmentator v2.01 data to improve bone segmentation performance for specific anatomical regions.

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
├── 00_upload_data.sh                   # Script to upload raw data to Azure
├── 01_preprocess.sh                    # Main data preprocessing pipeline
├── 02_get_model.sh                     # Download pre-trained model
├── data/                               # Local data storage
│   └── TotalSegmentator_v201.zip       # Raw TotalSegmentator dataset
├── envs/                               # Environment configurations
│   ├── data_prep_env.yaml              # Azure ML environment for preprocessing
│   └── local_conda.yaml                # Local development environment
├── model/                              # Model artifacts and configurations
│   └── MedImageParse3D/                # Pre-trained model directory
│       └── mlflow_model_folder/        # MLflow packaged model
├── scripts/                            # Utility scripts
│   ├── download_sample.sh              # Download sample data for local testing
│   └── view_nii.py                     # Interactive NIfTI file viewer
└── src/                                # Source code
    ├── data_prep/                      # Data preprocessing modules
    │   ├── data_prep_job.yaml          # Azure ML job configuration
    │   ├── extract_ksh.py              # Main extraction script
    │   └── parallel_extract_ksh.py     # Parallelized extraction script
    └── finetune/                       # Model fine-tuning modules (placeholder)
```

## Getting Started

### Prerequisites

- Azure CLI installed and configured
- Access to an Azure Machine Learning workspace
- Python 3.9+ with conda/pip

### Environment Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd mip3d-bone-ft
   ```

2. **Set up environment variables**:
   Create a `.env` file in the root directory:
   ```bash
   RESOURCE_GROUP=your-resource-group
   WORKSPACE_NAME=your-aml-workspace
   AZUREML_CPU_CLUSTER=your-compute-cluster
   ```

3. **Configure Azure CLI**:
   ```bash
   az login
   source .env
   az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME
   ```

### Data Processing Pipeline

#### Step 1: Upload Raw Data
```bash
./00_upload_data.sh
```
Uploads the TotalSegmentator v2.01 dataset to Azure ML as a data asset.

#### Step 2: Preprocess Data
```bash
./01_preprocess.sh
```
Runs the preprocessing pipeline that:
- Creates the Azure ML environment
- Executes the data extraction job
- Filters TotalSegmentator data for knee, shoulder, and hip regions
- Combines individual bone segmentations into joint-specific masks
- Creates a new data asset with processed image/mask pairs

#### Step 3: Download Model
```bash
./02_get_model.sh
```
Downloads and sets up the pre-trained MedImageParse3D model.

## Finetuning

The `src/finetune/` directory is intended for scripts and modules related to fine-tuning the MedImageParse3D model on the preprocessed datasets. This is where the transfer learning process will be implemented to adapt the model for specialized bone segmentation tasks.

## Data Processing Details

The preprocessing pipeline (`extract_ksh.py` and `parallel_extract_ksh.py`) performs the following operations:

1. **Data Extraction**: Processes TotalSegmentator v2.01 zip files containing CT scans and individual bone segmentations
2. **Joint Grouping**: Combines related bones into anatomical joint regions:
   - **Knee**: femur, tibia, patella (left/right)
   - **Shoulder**: humerus, scapula, clavicle (left/right)  
   - **Hip**: femur, hip bones, pelvis
3. **Mask Creation**: Generates binary masks for each joint category
4. **Output Structure**: Creates organized datasets with image/mask pairs for each joint type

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

The `scripts/` directory contains utility scripts for local development and testing:
- `download_sample.sh`: Downloads a small sample of the data for quick local testing and validation.
- `view_nii.py`: An interactive viewer to inspect NIfTI files (`.nii.gz`) locally.

## Dependencies

Key Python packages:
- `nibabel`: Medical image I/O
- `numpy`: Numerical computing
- `pathlib`: Path handling
- `zipfile`: Archive processing

See `envs/data_prep_env.yaml` for complete environment specification.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

See `LICENSE.md` for license information.

## Acknowledgments

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for the comprehensive anatomical segmentation dataset
- [MedImageParse3D](https://github.com/microsoft/MedImageParse) for the foundation model
- Azure Machine Learning for cloud infrastructure and MLOps capabilities

## Viewing NIfTI Files

A utility script is provided to view `.nii.gz` files locally.

### Usage

```bash
python scripts/view_nii.py <path_to_nii_file>
```

- The script launches an interactive Python-based NIfTI viewer.

### Prerequisites

- The local conda environment (`envs/local_conda.yaml`) must be active to ensure `nibabel` and `matplotlib` are available.