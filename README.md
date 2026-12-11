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
| `Makefile`, `scripts/` | Local commands, AKS job submission, and viewer |
| `envs/local_mamba.yaml` | Local Python and uv environment |
| `envs/requirements-local.txt` | Local viewer dependencies installed with uv |
| `docker/` | Portable preprocessing and CUDA/NCCL training images |
| `infra/` | Bash and Azure CLI for AKS Automatic, ACR, Storage, and identity |
| `k8s/` | Kueue, Kubeflow, Blob CSI, NAP, and workload manifests |
| `src/data_prep/` | Extractors for Kubernetes preprocessing jobs |
| `src/finetune/config.yaml` | Model, sampling, optimization, and loss settings |
| `src/finetune/MedImageParse3d/` | Vendored model implementation |
| `model/` | Local base model; ignored by Git |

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
scripts also require external tools: `make`, Azure CLI, `kubectl`, and AzCopy.
The interactive viewer requires a working graphical display, including display
support when using WSL.

This is **not a local training environment**. Preprocessing and training run in
the AKS container images under `docker/`.
Direct local dependencies are pinned; transitive dependencies are not locked.

## Run the AKS migration path

The operational path uses the resources under `infra/`, `docker/`, and `k8s/`.

The target platform uses:

- South Africa North
- AKS Automatic with Node Auto-Provisioning
- `Standard_ND96isr_H100_v5` with a zero-node baseline and a four-node maximum
- Eight to 32 one-GPU workers, selected per job
- `AKS_PYTORCH_MAX_EPOCHS=1` for the initial smoke test
- One GPU process per Kubernetes worker
- Kubeflow `PyTorchJob` plus Kueue gang admission
- AKS-managed NVIDIA GPU software and system nodes
- Basic public ACR
- Private Storage with workload identity and Blob CSI

Validate the Azure CLI configuration before deployment:

```bash
make aks-infra-preflight
```

Provision the Azure infrastructure:

```bash
make aks-infra-deploy
```

Build each image with job-specific values, import the dataset inside AKS,
upload the base checkpoint from a VNet-connected management host, then submit
the jobs:

```bash
AKS_DOCKERFILE=docker/Dockerfile.data-prep \
AKS_IMAGE_REPOSITORY=mip3d/data-prep \
AKS_IMAGE_TAG=v1 \
make aks-acr-build

AKS_DOCKERFILE=docker/Dockerfile.training \
AKS_IMAGE_REPOSITORY=mip3d/train \
AKS_IMAGE_TAG=v1 \
make aks-acr-build

AKS_IMAGE_REPOSITORY=mip3d/data-prep AKS_IMAGE_TAG=v1 \
make aks-data-import-submit
make aks-data-import-wait AKS_DATA_IMPORT_JOB_NAME=<job-name-from-submit>
make aks-storage-upload-model

AKS_IMAGE_REPOSITORY=mip3d/data-prep AKS_IMAGE_TAG=v1 \
make aks-preprocess-submit

AKS_IMAGE_REPOSITORY=mip3d/train AKS_IMAGE_TAG=v1 \
AKS_PYTORCH_WORKER_REPLICAS=8 AKS_PYTORCH_MAX_EPOCHS=1 \
make aks-pytorchjob-submit
```

Copy `.env.sample` values into `.env`. Keep secrets out of `.env`; the AKS
workflow uses Entra ID authentication. The sample contains only the Azure
sandbox target and globally unique resource names. Pass image, command, path,
worker-count, epoch-count, and job-name values with the individual Make target.

The pool supports one to four H100 VMs. Set
`AKS_PYTORCH_WORKER_REPLICAS` to 8, 16, 24, or 32 before rendering a job. Azure
still must enable `Standard_ND96isr_H100_v5` in South Africa North. The
current subscription preflight reports that this SKU is restricted.

Increase `AKS_PYTORCH_MAX_EPOCHS` only after the one-epoch smoke test writes a
checkpoint, predictions, metrics, and a run manifest successfully.

Run the standalone NCCL test before fine-tuning. It starts with TCP over the AKS
pod network. Enable InfiniBand only after an independent RDMA/NCCL benchmark
proves the required interfaces and libraries are available.

## Configure Azure access

The scripts expect the AKS Automatic cluster, Basic ACR, and private Storage
resources created by `infra/deploy.sh`. The upload path uses Microsoft Entra
authentication. AKS access uses workload identity.

Copy the configuration template, then edit its placeholder values:

```bash
cp .env.sample .env
```

Set the Azure target, authorized operator IP, ACR name, and Storage account
name. Add the workload identity client ID after provisioning prints it. Keep
`.env` out of Git.

Select the intended Azure context:

```bash
source .env
az login
az account set --subscription "$SUBSCRIPTION_ID"
az configure --defaults group="$RESOURCE_GROUP"
```

Check the active subscription before uploading the base checkpoint or
submitting jobs.
Grant the signed-in operator namespace-scoped pod and log read access after the
cluster exists:

```bash
make aks-rbac-reader-grant
make aks-rbac-reader-check
```

## Prepare the dataset and base checkpoint

The source is [TotalSegmentator v2.01](https://zenodo.org/records/10047292).
The repository does not download or store this archive on the local machine.
Submit the dataset import to AKS:

```bash
AKS_IMAGE_REPOSITORY=mip3d/data-prep AKS_IMAGE_TAG=v1 \
make aks-data-import-submit
make aks-data-import-wait AKS_DATA_IMPORT_JOB_NAME=<job-name-from-submit>
make aks-storage-upload-model

AKS_IMAGE_REPOSITORY=mip3d/data-prep AKS_IMAGE_TAG=v1 \
make aks-preprocess-submit
```

| Step | Result |
| --- | --- |
| `aks-data-import-submit` | Runs a resumable HTTPS download inside AKS |
| `aks-data-import-wait` | Waits for the import and checksum marker |
| `aks-storage-upload-model` | Uploads the base checkpoint to the `models` container |
| `aks-preprocess-submit` | Runs the parallel extractor on AKS and writes the `prepared` container |

The importer writes directly to the private Blob CSI mount through workload
identity. The file path `/data/raw/TotalSegmentator_v201.zip` inside the pod
maps directly to `raw/TotalSegmentator_v201.zip` in Blob Storage.

The data importer requests the `mip3d.io/compute-class: cpu` label. AKS Node
Auto-Provisioning places the job on the `mip3d-cpu` pool, which uses on-demand
`Standard_D8ds_v5` nodes. It does not run on the H100 pool. The CPU pool can
consolidate and scale the node back to zero after the job completes.

Storage public access remains disabled because subscription policy modifies it
to `Disabled`. Import the dataset from AKS. Use `aks-storage-upload-model` only
from a management host with DNS and network access to the Blob private endpoint.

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

The initial smoke-test manifest uses eight one-GPU workers and one epoch. The
worker count selects the H100 node target without changing infrastructure.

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

Training artifacts remain in the private `runs` container. The local NIfTI
viewer is not part of the AKS data-transfer workflow. Use it only with subject
data that is already available on the local machine:

The viewer displays axial, sagittal, and coronal slices with ground-truth and
prediction overlays:

```bash
python scripts/view_nii.py /path/to/subject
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
