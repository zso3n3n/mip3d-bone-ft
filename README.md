# MedImageParse3D Bone Fine-tuning

An experimental pipeline for text-prompted bone segmentation on TotalSegmentator
CT scans, using pretrained MedImageParse3D weights and Azure Machine Learning.
The goal is to improve segmentation around the knee, shoulder, and hip.

**Current scope:** The repository stores and displays 3D NIfTI volumes, but the
fine-tuning loader and model wrapper process individual 2D axial slices. This is
not a validated clinical application or a production inference service.

![NIfTI viewer example](docs/viewer_image.png)

## Repository map

| Path | Purpose |
| --- | --- |
| `Makefile`, `scripts/` | Local commands, Azure job submission, transfers, and viewer |
| `envs/local_mamba.yaml` | Local Python and uv environment |
| `envs/requirements-local.txt` | Local viewer dependencies installed with uv |
| `envs/data_prep_env.yaml` | Azure ML preprocessing environment |
| `envs/finetune_env.yaml` | Azure ML training environment |
| `src/data_prep/` | Extractors and preprocessing job definition |
| `src/finetune/config.yaml` | Model, sampling, optimization, and loss settings |
| `src/finetune/ft_job.yaml` | Azure ML training job, inputs, and resources |
| `src/finetune/MedImageParse3d/` | Vendored model implementation |
| `data/`, `model/` | Downloaded data and base model; ignored by Git |

## Set up the local environment

Run commands from the repository root in Linux or WSL Bash. Install
[mamba](https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html)
and initialize its shell support first.

Use mamba to install Python and uv, then use `uv pip` to install the local Python
packages:

```bash
mamba env create --file envs/local_mamba.yaml
mamba activate mip3d-bone-ft-local
uv pip install --python "$CONDA_PREFIX/bin/python" --requirements envs/requirements-local.txt
python scripts/view_nii.py --help
```

The local environment uses Python 3.11 and supports the NIfTI viewer. The workflow
scripts also require external tools: `make`, `wget`, Azure CLI with the `ml`
extension, and AzCopy. The interactive viewer requires a working graphical
display, including display support when using WSL.

This is **not a local training environment**. Preprocessing and training run in
separate Azure ML environments, which still use their existing Conda-format
definitions and Python 3.9. The local setup does not replace those definitions.
Direct local dependencies are pinned; transitive dependencies are not locked.

## Configure Azure access

The scripts expect an existing Azure ML workspace, datastore, CPU compute
cluster, and GPU compute cluster. They do not provision these resources.
You need permission to submit jobs, register data and environments, and access
storage. The compute identity also needs data access. Transfer scripts generate
SAS tokens and can require additional storage permissions.

Copy the configuration template, then edit its placeholder values:

```bash
cp .env.sample .env
```

Set the tenant, subscription, resource group, workspace, compute cluster names,
datastore, and storage account. Keep `.env` out of Git.

Follow the [Azure ML CLI setup guide](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-configure-cli?view=azureml-api-2)
to install the `ml` extension if needed. Then select the intended Azure context:

```bash
source .env
az login
az account set --subscription "$SUBSCRIPTION_ID"
az configure --defaults group="$RESOURCE_GROUP" workspace="$WORKSPACE_NAME"
```

These commands and several repository scripts change Azure CLI defaults. Check
the active subscription before uploading assets or submitting jobs.

## Prepare the dataset and base checkpoint

The source is [TotalSegmentator v2.01](https://zenodo.org/records/10047292).
The download script estimates the ZIP archive at approximately 23 GB.

Register the Azure environments before submitting their jobs:

```bash
make data-env
make finetune-env
```

These commands register Azure ML environments; they do not create local
environments. Then run the asset preparation steps:

```bash
make download-data
make upload-data
make preprocess
make download-model
make upload-model
```

| Step | Result |
| --- | --- |
| `download-data` | Downloads `data/TotalSegmentator_v201.zip` |
| `upload-data` | Uploads the ZIP and registers `totalsegmentator_v201_raw` |
| `preprocess` | Submits the parallel extractor, waits for completion, and registers `totalseg-ksh` |
| `download-model` | Downloads `MedImageParse3D` version 2 from the `azureml` registry |
| `upload-model` | Registers the **base checkpoint** as the `mip3d-base-checkpoint` data asset |

Despite the Makefile message, `upload-model` does not publish a fine-tuned model.
It registers `3Dseg_amos_focal20.safetensors` from the downloaded model.

If the assets already exist, reuse them instead of repeating every preparation
step. In particular, `download-model` expects the local `model/` directory not to
exist and stops if it is already present.

The preprocessing job references `totalsegmentator_v201_raw:1`. Training uses
`totalseg-ksh@latest`, `mip3d-base-checkpoint@latest`, and
`medimageparse3d-finetune@latest`. Check these references before reusing or
recreating assets; `latest` does not reproduce a fixed historical run.

### Extracted data

The active job runs `parallel_extract_ksh.py`. It copies the full CT volume and
writes one binary mask per available, nonempty target bone:

```text
<subject>/
  image.nii.gz
  femur_left_mask.nii.gz
  femur_right_mask.nii.gz
  ...
```

The 15 requested labels are left/right femur, tibia, patella, humerus, scapula,
clavicula, and hip, plus sacrum. **Requested labels are not confirmed dataset
coverage:** missing files and empty masks are skipped. The repository does not
record measured subject or class counts, including tibia/patella coverage.

Extraction does not crop joint regions or resample voxel spacing. The older
`extract_ksh.py` combines masks into joint-level outputs with a different layout;
it is not the path used by the current Azure job or expected by the training
loader.

## Fine-tune the model

Review both configuration files before submitting a job:

| File | Settings to check |
| --- | --- |
| `src/finetune/config.yaml` | Subject selection, splits, prompts, batch size, epochs, learning rates, losses, and saving |
| `src/finetune/ft_job.yaml` | Data/checkpoint/environment references, node count, process count, and communication settings |

The submission script sets the compute target from `AZUREML_GPU_CLUSTER`.
The checked-in job requests two `Standard_ND96isr_H100_v5` instances and eight
PyTorch processes per instance: 16 processes in total. Confirm that the selected
cluster and resource settings agree before submitting this large GPU job.

```bash
make finetune
```

The current implementation uses **DistributedDataParallel (DDP), not FSDP**.
The FSDP comment in `scripts/finetune.sh` is outdated.

### Current model and training behavior

The wrapper loads a FocalNet-based MedImageParse model with a pixel decoder and
text-conditioned decoder. It freezes the language encoder, adds bone-class and
existence heads, and averages decoder query masks into one binary mask for the
prompted bone. It does not emit a conventional 15-channel segmentation volume.

| Setting | Checked-in value or behavior |
| --- | --- |
| Subject selection | 10% of available subjects |
| Subject split | 80% training, 20% validation, no dedicated test split |
| Input | Individual axial slices, resized to 512 x 512 |
| Normalization | Per-slice percentiles calculated from positive-valued voxels, not fixed HU bounds |
| Training duration | 10 epochs |
| Batch size | 8 per process; nominal global batch 128 with 16 processes |
| Optimizer / scheduler | AdamW with component-specific rates / cosine |
| Automatic mixed precision | Disabled in the training configuration |
| Segmentation loss | 0.4 Dice + 0.3 focal + 0.3 Tversky, plus auxiliary losses |
| Prediction threshold | 0.25 |
| Experiment tracking | MLflow |

Splits use subject IDs, not individual slices. The seed is 123, but unsorted
filesystem traversal means that the seed alone does not guarantee identical
splits on another filesystem.

`train_pos_slice_ratio: 0.95` retains approximately 95% of positive slices; it
does not make the final dataset 95% positive. With the current configuration,
negative slices are retained.

### Outputs and viewing

The submission script writes outputs under the configured datastore at
`<job-name>/`:

```text
model/checkpoint_epoch_<epoch>.pt
preds/epoch_<epoch>/<subject>/
  image.nii.gz
  <bone>_mask.nii.gz
  <bone>_pred_mask.nii.gz
```

Checkpoint saving requires an eligible epoch (every three epochs or the final
epoch) and an improvement in the monitored validation Dice. Prediction volumes
for selected validation subjects are reconstructed from slices and saved
asynchronously on those saves.

Download predictions for a job and epoch:

```bash
./scripts/download_prediction_viewer_sample.sh <job-name> <epoch>
```

Downloads are placed under `data/pred_viewer/<job-name>/`. Inspect the downloaded
directories and pass a subject directory containing `image.nii.gz` and mask
files to the viewer:

```bash
python scripts/view_nii.py /path/to/subject
```

The viewer displays axial, sagittal, and coronal slices with ground-truth and
prediction overlays. To inspect mask information without a graphical display:

```bash
python scripts/view_nii.py /path/to/subject --info
```

## Known limitations

- Validation Dice is calculated from slice batches, not reconstructed 3D
  volumes. Metrics are not globally reduced across DDP ranks; rank 0 uses its
  local result for logging and checkpoint selection.
- `src/finetune/evaluate.py` uses an obsolete model-construction interface and
  does not reconstruct the current training model correctly. Do not treat it
  as a validated standalone evaluation path.
- Missing labels are skipped, and there is no dedicated test split or
  documented benchmark establishing segmentation quality.
- Azure assets and base container images use `latest` references, and some
  cloud dependencies are unpinned. The cloud setup is not fully reproducible.
- The repository has no project-level automated test suite or CI workflow.
  The vendored attention operator has its own test file.

These limitations are documented here, not fixed by the local setup changes.

## License and upstream projects

The [repository license](LICENSE.md) permits **non-commercial use only**,
including restrictions on internal business use. Check the dataset and
pretrained-model terms separately.

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
- [MedImageParse](https://github.com/microsoft/MedImageParse)
