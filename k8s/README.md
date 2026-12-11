# Kubernetes workload manifests

These manifests run preprocessing and PyTorch training on AKS Automatic. They
do not create Azure resources. `infra/deploy.sh` creates the cluster and
AKS Automatic NAP pools.

## Prerequisites

Install `kubectl`. `infra/deploy.sh` installs these pinned releases:

- Kueue v0.19.16 with `kubeflow.org/pytorchjob` integration
- Kubeflow Training Operator v1.8.1 with `kubeflow.org/v1`

AKS Automatic supplies workload identity, the OIDC issuer, managed system
nodes, Cilium networking, and Blob CSI. The deployment script enables Blob CSI
and creates one federated workload identity.

## Layout

| Path | Purpose |
| --- | --- |
| `base/` | Namespace, Kueue, storage, policy, preprocessing, and training |
| `infra/` | NAP `AKSNodeClass` and `NodePool` template |
| `overlays/example/` | Replaceable image, identity, and Storage values |
| `standalone/nccl-test/` | Independent NCCL test |
| `validate.sh` | Local render and static manifest checks |

## Identity

All workloads use the `mip3d-workload` service account and one federated managed
identity. The account can mount all four Blob CSI volumes through workload
identity.

## Storage

The infrastructure script creates:

- `raw`: source archive
- `prepared`: extracted training data
- `models`: base model
- `runs`: checkpoints, predictions, metrics, and run manifests

The importer has a separate writable PV over `raw`; all other raw consumers use
the read-only PV.

## GPU scheduling

The H100 NAP pool selects `Standard_ND96isr_H100_v5` with a zero-node baseline
and a four-node maximum. Every VM has eight GPUs.

Set the job target through `AKS_PYTORCH_WORKER_REPLICAS`. The renderer creates
that many one-GPU workers:

```bash
AKS_PYTORCH_WORKER_REPLICAS=8 make aks-render-pytorchjob-manifest
AKS_PYTORCH_WORKER_REPLICAS=16 make aks-render-pytorchjob-manifest
AKS_PYTORCH_WORKER_REPLICAS=24 make aks-render-pytorchjob-manifest
AKS_PYTORCH_WORKER_REPLICAS=32 make aks-render-pytorchjob-manifest
```

The infrastructure remains unchanged. Kueue admits no more than 32 GPUs for the
namespace.

## Network policy

The namespace denies traffic by default. It permits DNS, same-namespace
traffic, and HTTPS egress only for the data importer. No MLflow backend policy
is needed because MLflow is not deployed by default.

## Configure an overlay

Copy `overlays/example` and replace:

| Value | Meaning |
| --- | --- |
| `PREPROCESS_IMAGE`, `TRAIN_IMAGE` | Immutable image references |
| `WORKLOAD_IDENTITY_CLIENT_ID` | Managed identity client ID |
| `H100_PLACEMENT_POOL` | H100 node label value |
| `CPU_COMPUTE_CLASS` | CPU node label value |
| `BLOB_STORAGE_ACCOUNT` | Private Storage account |
| `BLOB_RESOURCE_GROUP` | Storage resource group |
| `BLOB_SUBSCRIPTION_ID` | Storage subscription |
| `RAW_BLOB_VOLUME_HANDLE` | Read-only raw PV handle |
| `RAW_IMPORT_BLOB_VOLUME_HANDLE` | Writable raw import PV handle |
| `PREPARED_BLOB_VOLUME_HANDLE` | Prepared data PV handle |
| `MODELS_BLOB_VOLUME_HANDLE` | Base model PV handle |
| `RUNS_BLOB_VOLUME_HANDLE` | Output PV handle |

## Validate and apply

```bash
make aks-k8s-validate
kubectl kustomize k8s/overlays/example
```

Run `make aks-operators-install` before using `VALIDATE_ON_CLUSTER=1` if the
operators are not already present.

Apply an overlay only after replacing every placeholder:

```bash
kubectl apply -k k8s/overlays/example
```
