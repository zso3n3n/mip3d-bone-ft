# Kubernetes workload manifests

This directory contains Kustomize manifests for the MIP3D preprocessing,
one-node eight-GPU test training, MLflow, and platform support resources. It
does not provision the Kubernetes cluster, operator CRDs, node pools, private
endpoints, storage accounts, or Azure identities.

## Prerequisites

Install and configure these cluster capabilities before applying the overlay:

- Kubernetes 1.27 or later
- Kueue, with Kubeflow integration enabled
- Kubeflow Training Operator `kubeflow.org/v1`
- Azure Blob CSI driver with workload identity support
- Azure Workload Identity and federated credentials
- H100 and CPU node labels described below
- A CNI that enforces `NetworkPolicy`

The base uses a `restricted` Pod Security namespace profile. Every application
pod runs as a non-root user, drops Linux capabilities, disables privilege
escalation, uses a runtime seccomp profile, and mounts writable temporary
volumes only where required.

## Layout

| Path | Purpose |
| --- | --- |
| `base/` | Namespace, accounts, Kueue queues, storage, networking, and workloads |
| `overlays/example/` | Replaceable values for images, identity, nodes, storage, and endpoints |
| `standalone/nccl-test/` | Independent two-worker NCCL all-reduce PyTorchJob and its queue |
| `validate.sh` | Kustomize and optional schema/client-server validation |

## Configure an overlay

Copy `overlays/example` to an environment-specific directory under
`overlays/`, then edit `values.env`. Do not commit real IDs, credentials, or
connection strings.

| Value | Meaning |
| --- | --- |
| `PREPROCESS_IMAGE`, `TRAIN_IMAGE`, `MLFLOW_IMAGE` | Immutable image references |
| `WORKLOAD_IDENTITY_CLIENT_ID` | Azure managed identity client ID for the federated service accounts |
| `H100_PLACEMENT_POOL` | Label value assigned only to the selected pair of eight-GPU H100 nodes |
| `CPU_COMPUTE_CLASS` | Value of `mip3d.io/compute-class` on CPU nodes |
| `BLOB_STORAGE_ACCOUNT` | Blob storage account name |
| `BLOB_RESOURCE_GROUP` | Resource group that owns the storage account |
| `BLOB_SUBSCRIPTION_ID` | Subscription containing the storage account |
| `RAW_BLOB_VOLUME_HANDLE` | Stable CSI handle for the raw container |
| `PREPARED_BLOB_VOLUME_HANDLE` | Stable CSI handle for the prepared container |
| `MODELS_BLOB_VOLUME_HANDLE` | Stable CSI handle for the models container |
| `RUNS_BLOB_VOLUME_HANDLE` | Stable CSI handle for the runs container |
| `PRIVATE_ENDPOINT_CIDR` | Narrow private endpoint CIDR for MLflow backend egress |

The `H100_PLACEMENT_POOL` value selects the dedicated H100 node pool. The test
PyTorchJob requests one GPU in each of eight worker pods and uses one torch
process per pod. The node pool can scale to two nodes later, when the full
16-GPU run has enough quota.

The resource requests are measured-style planning baselines: 8 CPU and 128 GiB
memory per training pod, with 50 GiB ephemeral storage. Adjust these from node
telemetry and the training profile before production use. Each training pod
also receives a 128 GiB memory-backed `/dev/shm` volume.

## Storage

`base/storage.yaml` contains:

1. Static Blob CSI PV/PVC pairs for read-only raw data and model inputs.
2. Static Blob CSI PV/PVC pairs for writable prepared data and run output.

Replace the values in the overlay. Every PV expects the matching named
container created by Bicep. The workload identity needs the required data-plane
permissions. A cluster that uses a different Blob CSI credential mode must
patch the PV parameters rather than commit account keys.

## MLflow

The MLflow Service is internal. Artifact storage uses the placeholder Blob
account from `values.env` and Azure workload identity. Metadata uses a Secret
named `mip3d-mlflow-backend` with key `backend-store-uri`; this Secret is
intentionally not included.

Create that Secret through the cluster's external-secret or secret-manager
integration. Its URI must point to the private metadata endpoint and contain
no values copied into Git. Add only the private endpoint's narrow CIDR through
`PRIVATE_ENDPOINT_CIDR`. The checked-in RFC 5737 value is not routable and is a
deliberate placeholder.

## Validate and apply

Render all manifests:

```bash
./k8s/validate.sh
kubectl kustomize k8s/overlays/example
```

When the configured context can reach a cluster, set
`VALIDATE_ON_CLUSTER=1 ./k8s/validate.sh` to run
`kubectl apply --dry-run=client`. Install the custom CRDs before that optional
step.

Apply only after replacing placeholders:

```bash
kubectl apply -k k8s/overlays/example
```

Kueue admits the preprocessing Job and training PyTorchJob when queue capacity
is available. Their manifest `suspend: true` settings are admission controls;
do not manually remove them when using the Kueue integration.

Run the standalone NCCL check after installing the same H100 labels:

```bash
kubectl kustomize k8s/standalone/nccl-test
kubectl apply -k k8s/standalone/nccl-test
kubectl logs -n mip3d-bone-ft \
  -l training-job=nccl-all-reduce-test \
  --all-containers
```

Replace the standalone PyTorch image with a CUDA/NCCL image that contains the
Python and PyTorch versions used by the training environment.
