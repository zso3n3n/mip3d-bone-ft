# AKS Automatic infrastructure

The Bash scripts in this directory create the lightweight demo infrastructure
with Azure CLI. Copy `.env.sample` to `.env`. Replace the Azure target and
resource-name placeholders before preflight. Keep the workload identity client
ID placeholder until provisioning prints the generated value. Do not commit
the populated file.

## Resources

The provisioning script creates or reconciles:

- One resource group and custom VNet.
- API server, user-node, managed-system-node, and private-endpoint subnets.
- AKS Automatic with a public API endpoint restricted to
  `AKS_API_ALLOWED_IPS`.
- AKS-managed system nodes and Node Auto-Provisioning.
- CPU and exact-SKU H100 NAP pools.
- Basic ACR with admin access disabled.
- Private StorageV2/LRS with shared-key and anonymous access disabled.
- Blob private endpoint and private DNS.
- One AKS cluster identity and one workload identity.
- One Kubernetes service account federation for the demo namespace.
- Storage Blob Data Contributor and Network Contributor assignments.
- Pinned Kueue v0.19.16 and Kubeflow Training Operator v1.8.1. The AKS
  Automatic Kueue overlay removes optional visibility resources blocked by
  managed-namespace policy and disables the matching visibility feature.

The GPU `NodePool` uses `Standard_ND96isr_H100_v5`, starts at zero, and has a
hard limit equal to four VMs. The VM provides eight GPUs, so the total pool
capacity is 32 GPUs. Job submission controls the requested GPU count. It does
not modify infrastructure.

Do not create a Log Analytics workspace. AKS Automatic supplies the monitoring
baseline. MLflow is not part of the default sandbox.

## Organization policies

The target subscription uses policy to modify Storage settings:

- Disable anonymous Blob access.
- Disable shared-key access.
- Disable Storage public network access.

The deployment keeps these values compliant. Storage Blob access remains
available only through the private endpoint and Microsoft Entra workload
identity. The script does not add policy exclusions.

The AKS node OS auto-upgrade policy is satisfied by AKS Automatic. The
subscription also denies AKS definitions with more than 10 ARM agent pools;
this design has no user ARM agent pools.

## Preflight

Run the read-only checks before provisioning:

```bash
make aks-infra-preflight
```

Preflight verifies the subscription tenant, AKS region, placeholders, names,
authorized API ranges, and the four-node GPU ceiling. Azure validates H100
availability during node-pool provisioning.

The storage private endpoint receives an explicit Blob A record in the linked
private DNS zone. This avoids Blob CSI mount timeouts when private endpoint
DNS integration does not create the record automatically.

## Provision

```bash
make aks-infra-deploy
```

The script is idempotent for normal reruns. It also installs the two pinned
operators and enables Kueue's `kubeflow.org/pytorchjob` integration. If an
existing cluster has the same
name but is not the `Automatic` SKU, it stops. AKS does not support an in-place
Standard-to-Automatic migration. Use a new cluster name or remove the old
resource group.

After provisioning, set `AKS_WORKLOAD_IDENTITY_CLIENT_ID` to the value printed
by the script before rendering the Kubernetes overlay.

## Configure node capacity per job

Set `AKS_PYTORCH_WORKER_REPLICAS` before rendering a `PyTorchJob`:

| Worker replicas | GPUs | Target H100 nodes |
| ---: | ---: | ---: |
| 8 | 8 | 1 |
| 16 | 16 | 2 |
| 24 | 24 | 3 |
| 32 | 32 | 4 |

Each worker requests one GPU. Infrastructure remains unchanged between these
job sizes. Kueue rejects jobs above 32 GPUs.

## Destroy

First run the safety message:

```bash
make aks-infra-destroy
```

Then confirm the resource group deletion:

```bash
make aks-infra-destroy-confirm
```

Deleting the resource group removes all resources created by the script.

## Grant read-only AKS access

Grant namespace-scoped pod and log read access when another operator needs
cluster visibility:

```bash
make aks-rbac-reader-grant
make aks-rbac-reader-check
```
