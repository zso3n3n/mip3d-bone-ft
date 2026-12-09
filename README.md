# MedImageParse3D Bone Fine-tuning

An experimental pipeline for text-prompted bone segmentation on TotalSegmentator
CT scans, using pretrained MedImageParse3D weights and Azure Kubernetes Service.
The goal is to improve segmentation around the knee, shoulder, and hip.

**Current scope:** The repository stores and displays 3D NIfTI volumes, but the
fine-tuning loader and model wrapper process individual 2D axial slices. This is
not a validated clinical application or a production inference service.

![NIfTI viewer example](docs/viewer_image.png)

## Repository map

| Path | Purpose |
| --- | --- |
| `Makefile`, `scripts/` | Local commands, AKS job submission, transfers, and viewer |
| `envs/local_mamba.yaml` | Local Python and uv environment |
| `envs/requirements-local.txt` | Local viewer dependencies installed with uv |
| `docker/` | Portable preprocessing and CUDA/NCCL training images |
| `infra/` | Bicep for the AKS, ACR, Storage, identity, and monitoring foundation |
| `k8s/` | Kueue, Kubeflow, Blob CSI, MLflow, and workload manifests |
| `src/data_prep/` | Extractors for Kubernetes preprocessing jobs |
| `src/finetune/config.yaml` | Model, sampling, optimization, and loss settings |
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
scripts also require external tools: `make`, `wget`, Azure CLI, `kubectl`, and
AzCopy. The interactive viewer requires a working graphical
display, including display support when using WSL.

This is **not a local training environment**. Preprocessing and training run in
the AKS container images under `docker/`.
Direct local dependencies are pinned; transitive dependencies are not locked.

## Run the AKS migration path

The operational path uses the resources under `infra/`, `docker/`, and `k8s/`.

The target platform uses:

- South Africa North
- One `Standard_ND96isr_H100_v5` node for the initial test
- The same pool can scale to two nodes for the later full run
- Eight one-GPU workers and `AKS_PYTORCH_MAX_EPOCHS=1` for the initial smoke test
- One GPU process per Kubernetes worker
- Kubeflow `PyTorchJob` plus Kueue gang admission
- AKS-managed NVIDIA GPU software
- New private ACR and Storage resources
- Workload identity and Blob CSI

Validate the infrastructure templates before deployment:

```bash
make aks-bicep-whatif
```

Build the images, upload the raw data and base checkpoint, then render and
submit the jobs:

```bash
make aks-acr-build
make aks-storage-upload-data
make aks-storage-upload-model
make aks-render-preprocess-manifest
make aks-preprocess-submit
make aks-render-pytorchjob-manifest
make aks-pytorchjob-submit
```

Copy `.env.sample` values into `.env`. Keep secrets out of `.env`; the AKS
workflow uses Entra ID authentication. The sample contains values for the
cluster, ACR, Storage, workload identity, and immutable job inputs.

The one-node test uses the 96 vCPUs that are currently available. Azure still
must enable `Standard_ND96isr_H100_v5` for the target subscription in South
Africa North. Release other H100 capacity or increase quota before the later
two-node run.

Increase `AKS_PYTORCH_MAX_EPOCHS` only after the one-epoch smoke test writes a
checkpoint, predictions, metrics, and a run manifest successfully.

Run the standalone NCCL test before fine-tuning. It starts with TCP over the AKS
pod network. Enable InfiniBand only after an independent RDMA/NCCL benchmark
proves the required interfaces and libraries are available.

## Configure Azure access

The scripts expect the AKS cluster, ACR, and private Storage resources described
by `infra/main.bicep`. The upload path uses Entra ID authentication. AKS access
uses workload identity.

Copy the configuration template, then edit its placeholder values:

```bash
cp .env.sample .env
```

Set the tenant, subscription, resource group, AKS cluster, ACR, Storage,
workload identity, and immutable input values. Keep `.env` out of Git.

Select the intended Azure context:

```bash
source .env
az login
az account set --subscription "$SUBSCRIPTION_ID"
az configure --defaults group="$AKS_RESOURCE_GROUP"
```

Check the active subscription before uploading data or submitting jobs.

## Prepare the dataset and base checkpoint

The source is [TotalSegmentator v2.01](https://zenodo.org/records/10047292).
The download script estimates the ZIP archive at approximately 23 GB.

Run the data preparation steps:

```bash
make download-data
make aks-storage-upload-data
make aks-storage-upload-model
make aks-preprocess-submit
```

| Step | Result |
| --- | --- |
| `download-data` | Downloads `data/TotalSegmentator_v201.zip` |
| `aks-storage-upload-data` | Uploads the ZIP to the `raw` container |
| `aks-storage-upload-model` | Uploads the base checkpoint to the `models` container |
| `aks-preprocess-submit` | Runs the parallel extractor on AKS and writes the `prepared` container |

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
it is not the path used by the Kubernetes job or expected by the training
loader.

## Fine-tune the model

Review the training and manifest configuration before submitting a job:

| File | Settings to check |
| --- | --- |
| `src/finetune/config.yaml` | Subject selection, splits, prompts, batch size, epochs, learning rates, losses, and saving |
| `k8s/base/training-pytorchjob.yaml` | Worker count, GPU requests, storage mounts, and communication settings |
| `.env` | AKS cluster, image, data version, and epoch-count settings |

The initial smoke-test manifest uses one
`Standard_ND96isr_H100_v5` node, eight one-GPU workers, and one epoch.

```bash
make aks-pytorchjob-submit
```

The current implementation uses **DistributedDataParallel (DDP), not FSDP**.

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

The training job writes versioned outputs under the `runs/<job-name>/` Blob
path:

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

Download artifacts for a run:

```bash
AKS_ARTIFACT_REMOTE_PATH=runs/<job-name> make aks-artifact-download
```

Downloads are placed under `artifacts/aks/downloads`. Inspect the downloaded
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
  volumes.
- `src/finetune/evaluate.py` uses an obsolete model-construction interface and
  does not reconstruct the current training model correctly. Do not treat it
  as a validated standalone evaluation path.
- Missing labels are skipped, and there is no dedicated test split or
  documented benchmark establishing segmentation quality.
- Container and Kubernetes references must be pinned to immutable image digests
  before production use.
- The repository has no project-level automated test suite or CI workflow.
  The vendored attention operator has its own test file.

These limitations are documented here, not fixed by the local setup changes.

## License and upstream projects

The [repository license](LICENSE.md) permits **non-commercial use only**,
including restrictions on internal business use. Check the dataset and
pretrained-model terms separately.

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
- [MedImageParse](https://github.com/microsoft/MedImageParse)
