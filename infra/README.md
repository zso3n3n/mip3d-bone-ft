# AKS infrastructure

This directory deploys a private, workload-identity-enabled AKS Standard cluster in **South Africa North**. The subscription-scope `main.bicep` can create the resource group or target an existing resource group. It delegates regional resources to `modules/platform.bicep`.

## Resources

- AKS Standard with Azure RBAC and a private API server.
- System CPU pool (`Standard_D4ds_v5`, 1-3 nodes).
- CPU preparation pool (`Standard_D8ds_v5`, 0-2 nodes).
- Dedicated GPU pool (`Standard_ND96isr_H100_v5`, fixed at 0-1 or 1-1 during the initial test).
- Managed NVIDIA GPU driver, device plug-in, and metrics components.
- Azure CNI networking, private endpoints for ACR and Blob Storage, and private DNS zones.
- Premium ACR with admin access and public network access disabled.
- StorageV2 with shared-key access and public network access disabled.
- Log Analytics integration for AKS.
- Separate user-assigned identities for AKS control-plane operations and workload identity.
- OIDC issuer, AKS workload identity, and federated credentials for preprocessing, training, and MLflow service accounts.
- Network Contributor, AcrPull, and Storage Blob Data Contributor role assignments.

The initial parameter file sets `gpuNodeCount=0`, `gpuMinNodeCount=0`,
`gpuMaxNodeCount=4`, and `deployGpuNodePool=false`. The flag stays false while
the target SKU is unavailable to the subscription. After SKU enablement, set
`deployGpuNodePool=true` and run the incremental deployment. The pool can stay
at zero when idle. The one-node test admits eight GPU workers, so the
autoscaler starts one node if one node's family quota is available.

The GPU pool has an `h100`-only `NoSchedule` taint. Workloads must request
`nvidia.com/gpu` and include this toleration:

```yaml
tolerations:
  - key: workload.azure.com/accelerator
    operator: Equal
    value: h100
    effect: NoSchedule
nodeSelector:
  workload.azure.com/pool: gpu-h100
```

## Review parameters

Edit `parameters/dev.bicepparam`. Names for globally unique ACR and Storage resources derive from the resource group ID, so the file contains no subscription IDs, object IDs, credentials, or `.env` references.

Set `createResourceGroup = false` to target a resource group that already exists.

Confirm that the subscription has quota for `Standard_ND96isr_H100_v5` in South Africa North before deployment.

## Storage-only foundation

The current authorized provisioning path creates the resource group and
Storage account without AKS:

```bash
az bicep build --file infra/storage-only.bicep
az bicep build-params --file infra/parameters/storage-only.bicepparam
az deployment sub what-if \
  --location southafricanorth \
  --template-file infra/storage-only.bicep \
  --parameters infra/parameters/storage-only.bicepparam
```

The resulting Storage account has public access and shared keys disabled.
Upload through a private endpoint or approved network path by using Entra ID.

## Validate

```bash
az bicep build --file infra/main.bicep
az bicep build-params --file infra/parameters/dev.bicepparam
```

## What-if

Sign in to Azure CLI, select the intended subscription, and run:

```bash
infra/deploy.sh --mode what-if
```

To select a subscription explicitly:

```bash
infra/deploy.sh --mode what-if --subscription <subscription-id-or-name>
```

## Deploy

Deployment is intentionally a separate explicit action:

```bash
infra/deploy.sh --mode deploy
```

The deployment requires permissions to create resources and role assignments at the target scope. The AKS private API server requires private DNS and network connectivity from the deployment operator or management host.
