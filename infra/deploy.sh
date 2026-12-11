#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AKS_ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../scripts/aks-common.sh
source "${AKS_ROOT_DIR}/scripts/aks-common.sh"
aks_load_env

usage() {
  cat <<'EOF'
Usage: infra/deploy.sh {preflight|provision}

preflight  Validate the active subscription, region, and configuration.
provision  Create or reconcile the lightweight AKS Automatic sandbox.

Set configuration in .env or export ENV_FILE=/path/to/environment-file.
EOF
}

infra_require_integer_between() {
  local name="$1"
  local value="$2"
  local minimum="$3"
  local maximum="$4"

  aks_require_integer "${name}" "${value}"
  (( value >= minimum && value <= maximum )) ||
    aks_die "${name} must be between ${minimum} and ${maximum}; received ${value}."
}

infra_validate_configuration() {
  aks_require_value AKS_CLUSTER_NAME "${AKS_CLUSTER_NAME:-}"
  : "${AKS_NAMESPACE:=mip3d-bone-ft}"
  : "${AKS_CLUSTER_IDENTITY_NAME:=mip3d-bone-cluster-identity}"
  : "${AKS_WORKLOAD_IDENTITY_NAME:=mip3d-bone-workload-identity}"
  : "${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT:=mip3d-workload}"
  : "${AKS_VNET_NAME:=mip3d-bone-vnet}"
  : "${AKS_VNET_ADDRESS_SPACE:=10.40.0.0/16}"
  : "${AKS_API_SUBNET_NAME:=api-server}"
  : "${AKS_API_SUBNET_PREFIX:=10.40.0.0/28}"
  : "${AKS_USER_NODE_SUBNET_NAME:=user-nodes}"
  : "${AKS_USER_NODE_SUBNET_PREFIX:=10.40.1.0/24}"
  : "${AKS_SYSTEM_NODE_SUBNET_NAME:=system-nodes}"
  : "${AKS_SYSTEM_NODE_SUBNET_PREFIX:=10.40.2.0/26}"
  : "${AKS_PRIVATE_ENDPOINT_SUBNET_NAME:=private-endpoints}"
  : "${AKS_PRIVATE_ENDPOINT_SUBNET_PREFIX:=10.40.3.0/24}"

  local required_values=(
    TENANT_ID
    SUBSCRIPTION_ID
    RESOURCE_GROUP
    AKS_REGION
    AKS_CLUSTER_NAME
    AKS_NAMESPACE
    AKS_CLUSTER_IDENTITY_NAME
    AKS_WORKLOAD_IDENTITY_NAME
    AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT
    AKS_VNET_NAME
    AKS_VNET_ADDRESS_SPACE
    AKS_API_SUBNET_NAME
    AKS_API_SUBNET_PREFIX
    AKS_USER_NODE_SUBNET_NAME
    AKS_USER_NODE_SUBNET_PREFIX
    AKS_SYSTEM_NODE_SUBNET_NAME
    AKS_SYSTEM_NODE_SUBNET_PREFIX
    AKS_PRIVATE_ENDPOINT_SUBNET_NAME
    AKS_PRIVATE_ENDPOINT_SUBNET_PREFIX
    AKS_API_ALLOWED_IPS
    ACR_NAME
    STORAGE_ACCOUNT_NAME
  )
  local name

  for name in "${required_values[@]}"; do
    aks_require_value "${name}" "${!name:-}"
  done

  aks_validate_k8s_name AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT \
    "${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}"
  aks_validate_k8s_name AKS_NAMESPACE "${AKS_NAMESPACE}"
  infra_require_integer_between AKS_H100_MAX_NODES \
    "${AKS_H100_MAX_NODES:-4}" 4 4

  [[ "${ACR_NAME}" =~ ^[a-z0-9]{5,50}$ ]] ||
    aks_die "ACR_NAME must contain 5-50 lowercase letters or digits."
  [[ "${STORAGE_ACCOUNT_NAME}" =~ ^[a-z0-9]{3,24}$ ]] ||
    aks_die "STORAGE_ACCOUNT_NAME must contain 3-24 lowercase letters or digits."
  [[ "${AKS_API_ALLOWED_IPS}" != *"0.0.0.0/0"* ]] ||
    aks_die "AKS_API_ALLOWED_IPS must not contain 0.0.0.0/0."
  [[ "${AKS_API_ALLOWED_IPS}" != *"::/0"* ]] ||
    aks_die "AKS_API_ALLOWED_IPS must not contain ::/0."

  : "${AKS_H100_VM_SIZE:=Standard_ND96isr_H100_v5}"
  : "${AKS_H100_VCPUS_PER_NODE:=96}"
  : "${AKS_H100_GPUS_PER_NODE:=8}"
  : "${AKS_H100_MAX_NODES:=4}"
  [[ "${AKS_H100_VM_SIZE}" == "Standard_ND96isr_H100_v5" ]] ||
    aks_die "AKS_H100_VM_SIZE must be Standard_ND96isr_H100_v5."
  [[ "${AKS_H100_VCPUS_PER_NODE}" == "96" ]] ||
    aks_die "AKS_H100_VCPUS_PER_NODE must be 96."
  [[ "${AKS_H100_GPUS_PER_NODE}" == "8" ]] ||
    aks_die "AKS_H100_GPUS_PER_NODE must be 8."
}

infra_preflight() {
  local actual_tenant
  local automatic_cluster_versions

  aks_require_command az
  aks_require_command envsubst
  aks_require_command kubectl
  infra_validate_configuration
  aks_select_subscription

  actual_tenant="$(az account show --subscription "${SUBSCRIPTION_ID}" \
    --query tenantId -o tsv)"
  [[ "${actual_tenant}" == "${TENANT_ID}" ]] ||
    aks_die "TENANT_ID does not match the active subscription tenant."

  automatic_cluster_versions="$(
    az aks get-versions --subscription "${SUBSCRIPTION_ID}" \
      --location "${AKS_REGION}" --query "length(values)" -o tsv
  )"
  (( automatic_cluster_versions > 0 )) ||
    aks_die "No AKS versions are available in ${AKS_REGION}."

  printf 'Preflight passed for %s in %s.\n' \
    "${SUBSCRIPTION_ID}" "${AKS_REGION}"
  printf 'H100 capacity limit: %s nodes, %s GPUs.\n' \
    "${AKS_H100_MAX_NODES:-4}" \
    "$(( ${AKS_H100_MAX_NODES:-4} * ${AKS_H100_GPUS_PER_NODE:-8} ))"
}

infra_resource_exists() {
  local resource_id="$1"
  az resource show --ids "${resource_id}" --only-show-errors >/dev/null 2>&1
}

infra_ensure_providers() {
  local provider
  local providers=(
    Microsoft.ContainerRegistry
    Microsoft.ContainerService
    Microsoft.ManagedIdentity
    Microsoft.Network
    Microsoft.PolicyInsights
    Microsoft.Storage
  )

  for provider in "${providers[@]}"; do
    az provider register --subscription "${SUBSCRIPTION_ID}" \
      --namespace "${provider}" --wait --output none
  done
}

infra_ensure_subnet() {
  local name="$1"
  local prefix="$2"
  local delegation="${3:-}"
  local subnet_id
  local arguments=(
    --subscription "${SUBSCRIPTION_ID}"
    --resource-group "${RESOURCE_GROUP}"
    --vnet-name "${AKS_VNET_NAME}"
    --name "${name}"
    --address-prefixes "${prefix}"
  )

  subnet_id="$(az network vnet subnet list \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" \
    --vnet-name "${AKS_VNET_NAME}" \
    --query "[?name=='${name}'].id | [0]" -o tsv)"
  if [[ -n "${subnet_id}" ]]; then
    printf '%s\n' "${subnet_id}"
    return
  fi

  if [[ -n "${delegation}" ]]; then
    arguments+=(--delegations "${delegation}")
  fi
  if [[ "${name}" == "${AKS_PRIVATE_ENDPOINT_SUBNET_NAME}" ]]; then
    arguments+=(--disable-private-endpoint-network-policies true)
  fi
  az network vnet subnet create "${arguments[@]}" --query id -o tsv
}

infra_ensure_role_assignment() {
  local scope="$1"
  local role="$2"
  local principal_id="$3"
  local existing

  existing="$(
    az role assignment list --subscription "${SUBSCRIPTION_ID}" \
      --scope "${scope}" --assignee-object-id "${principal_id}" \
      --query "[?roleDefinitionName=='${role}'].id | [0]" -o tsv
  )"
  if [[ -z "${existing}" ]]; then
    az role assignment create --subscription "${SUBSCRIPTION_ID}" \
      --scope "${scope}" --role "${role}" \
      --assignee-object-id "${principal_id}" \
      --assignee-principal-type ServicePrincipal \
      --output none
  fi
}

infra_ensure_identity() {
  local name="$1"

  if ! az identity show --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${name}" \
    --only-show-errors >/dev/null 2>&1; then
    az identity create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --name "${name}" --tags workload=mip3d-bone-ft managedBy=azure-cli \
      --output none
  fi
}

infra_ensure_storage() {
  local storage_id
  local private_endpoint_name
  local private_endpoint_ip
  local record_ip
  local zone_name="privatelink.blob.core.windows.net"
  local container
  local containers=(raw prepared models runs)

  if ! az storage account show --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${STORAGE_ACCOUNT_NAME}" --only-show-errors >/dev/null 2>&1; then
    az storage account create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --location "${AKS_REGION}" --name "${STORAGE_ACCOUNT_NAME}" \
      --sku Standard_LRS --kind StorageV2 --https-only true \
      --min-tls-version TLS1_2 --allow-blob-public-access false \
      --allow-shared-key-access false --public-network-access Disabled \
      --default-action Deny --tags workload=mip3d-bone-ft \
      managedBy=azure-cli --output none
  fi

  az storage account update --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${STORAGE_ACCOUNT_NAME}" \
    --https-only true --min-tls-version TLS1_2 \
    --allow-blob-public-access false --allow-shared-key-access false \
    --public-network-access Disabled --output none

  for container in "${containers[@]}"; do
    if ! az storage container-rm exists --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --storage-account "${STORAGE_ACCOUNT_NAME}" --name "${container}" \
      --query exists -o tsv | grep -qx true; then
      az storage container-rm create --subscription "${SUBSCRIPTION_ID}" \
        --resource-group "${RESOURCE_GROUP}" \
        --storage-account "${STORAGE_ACCOUNT_NAME}" --name "${container}" \
        --public-access off --output none
    fi
  done

  storage_id="$(
    az storage account show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${STORAGE_ACCOUNT_NAME}" --query id -o tsv
  )"
  private_endpoint_name="${STORAGE_ACCOUNT_NAME}-blob-pe"
  if ! infra_resource_exists \
    "/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RESOURCE_GROUP}/providers/Microsoft.Network/privateEndpoints/${private_endpoint_name}"; then
    az network private-endpoint create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --name "${private_endpoint_name}" \
      --subnet "${AKS_PRIVATE_ENDPOINT_SUBNET_ID}" \
      --private-connection-resource-id "${storage_id}" \
      --group-id blob --connection-name "${private_endpoint_name}-connection" \
      --output none
  fi

  if ! az network private-dns zone show \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${zone_name}" \
    --only-show-errors >/dev/null 2>&1; then
    az network private-dns zone create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --name "${zone_name}" \
      --output none
  fi
  if ! az network private-dns link vnet show \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --zone-name "${zone_name}" \
    --name "${AKS_VNET_NAME}-blob-link" \
    --only-show-errors >/dev/null 2>&1; then
    az network private-dns link vnet create \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --zone-name "${zone_name}" \
      --name "${AKS_VNET_NAME}-blob-link" \
      --virtual-network "${AKS_VNET_ID}" --registration-enabled false \
      --output none
  fi

  if ! az network private-endpoint dns-zone-group show \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" \
    --endpoint-name "${private_endpoint_name}" \
    --name storage --only-show-errors >/dev/null 2>&1; then
    az network private-endpoint dns-zone-group create \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --endpoint-name "${private_endpoint_name}" --name storage \
      --private-dns-zone "${zone_name}" --zone-name blob \
      --output none
  fi

  private_endpoint_ip="$(
    az network private-endpoint show \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${private_endpoint_name}" \
      --query "customDnsConfigs[?fqdn=='${STORAGE_ACCOUNT_NAME}.blob.core.windows.net'].ipAddresses[0] | [0]" \
      -o tsv
  )"
  [[ -n "${private_endpoint_ip}" ]] ||
    aks_die "Private Blob endpoint ${private_endpoint_name} has no IP address."
  if ! az network private-dns record-set a show \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" \
    --zone-name "${zone_name}" \
    --name "${STORAGE_ACCOUNT_NAME}" \
    --only-show-errors >/dev/null 2>&1; then
    az network private-dns record-set a create \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --zone-name "${zone_name}" \
      --name "${STORAGE_ACCOUNT_NAME}" \
      --ttl 60 --output none
  fi
  while read -r record_ip; do
    [[ -n "${record_ip}" ]] || continue
    [[ "${record_ip}" == "${private_endpoint_ip}" ]] && continue
    az network private-dns record-set a remove-record \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --zone-name "${zone_name}" \
      --record-set-name "${STORAGE_ACCOUNT_NAME}" \
      --ipv4-address "${record_ip}" --output none
  done < <(
    az network private-dns record-set a show \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --zone-name "${zone_name}" \
      --name "${STORAGE_ACCOUNT_NAME}" \
      --query 'aRecords[].ipv4Address' -o tsv
  )
  if [[ "$(
    az network private-dns record-set a show \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --zone-name "${zone_name}" \
      --name "${STORAGE_ACCOUNT_NAME}" \
      --query "contains(aRecords[].ipv4Address, '${private_endpoint_ip}')" -o tsv
  )" != "true" ]]; then
    az network private-dns record-set a add-record \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --zone-name "${zone_name}" \
      --record-set-name "${STORAGE_ACCOUNT_NAME}" \
      --ipv4-address "${private_endpoint_ip}" --output none
  fi
}

infra_ensure_registry() {
  local acr_id

  if ! az acr show --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" \
    --only-show-errors >/dev/null 2>&1; then
    az acr create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --name "${ACR_NAME}" --sku Basic --admin-enabled false \
      --public-network-enabled true \
      --tags workload=mip3d-bone-ft managedBy=azure-cli \
      --output none
  fi

  acr_id="$(
    az acr show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" \
      --query id -o tsv
  )"
  printf '%s\n' "${acr_id}"
}

infra_ensure_cluster() {
  local acr_id="$1"
  local cluster_identity_id
  local managed_gpu_cpus

  cluster_identity_id="$(
    az identity show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${AKS_CLUSTER_IDENTITY_NAME}" --query id -o tsv
  )"
  managed_gpu_cpus="$(( AKS_H100_MAX_NODES * AKS_H100_VCPUS_PER_NODE ))"

  if ! az aks show --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${AKS_CLUSTER_NAME}" \
    --only-show-errors >/dev/null 2>&1; then
    az aks create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --name "${AKS_CLUSTER_NAME}" --sku automatic --enable-hosted-system \
      --assign-identity "${cluster_identity_id}" \
      --apiserver-subnet-id "${AKS_API_SUBNET_ID}" \
      --node-subnet-id "${AKS_USER_NODE_SUBNET_ID}" \
      --system-node-subnet-id "${AKS_SYSTEM_NODE_SUBNET_ID}" \
      --api-server-authorized-ip-ranges "${AKS_API_ALLOWED_IPS}" \
      --attach-acr "${acr_id}" --enable-blob-driver --no-ssh-key \
      --tags workload=mip3d-bone-ft managedBy=azure-cli \
      --output none
  else
    [[ "$(
      az aks show --subscription "${SUBSCRIPTION_ID}" \
        --resource-group "${RESOURCE_GROUP}" --name "${AKS_CLUSTER_NAME}" \
        --query sku.name -o tsv
    )" == "Automatic" ]] ||
      aks_die "Existing cluster ${AKS_CLUSTER_NAME} is not Automatic. Use a new cluster name or destroy the old resource group."
    az aks update --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --name "${AKS_CLUSTER_NAME}" \
      --api-server-authorized-ip-ranges "${AKS_API_ALLOWED_IPS}" \
      --attach-acr "${acr_id}" --enable-blob-driver --yes --output none
    az aks wait --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --name "${AKS_CLUSTER_NAME}" \
      --updated --timeout 1800
  fi

  az aks get-credentials --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${AKS_CLUSTER_NAME}" \
    --overwrite-existing
  kubectl config set-context --current --namespace="${AKS_NAMESPACE}" >/dev/null

  export AKS_H100_VM_SIZE AKS_H100_MAX_NODES AKS_H100_VCPUS_PER_NODE
  export AKS_H100_MAX_CPUS="${managed_gpu_cpus}"
  export AKS_H100_MAX_GPUS="$(( AKS_H100_MAX_NODES * AKS_H100_GPUS_PER_NODE ))"
  mkdir -p "${AKS_ROOT_DIR}/artifacts/aks"
  envsubst '${AKS_H100_VM_SIZE} ${AKS_H100_MAX_CPUS} ${AKS_H100_MAX_GPUS}' \
    < "${AKS_ROOT_DIR}/k8s/infra/node-pools.yaml.template" \
    > "${AKS_ROOT_DIR}/artifacts/aks/node-pools.yaml"
  kubectl apply -f "${AKS_ROOT_DIR}/artifacts/aks/node-pools.yaml"
}

infra_ensure_workload_identity() {
  local issuer
  local workload_client_id
  local workload_principal_id
  local storage_id
  local existing_issuer

  issuer="$(
    az aks show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${AKS_CLUSTER_NAME}" --query oidcIssuerProfile.issuerUrl -o tsv
  )"
  workload_client_id="$(
    az identity show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${AKS_WORKLOAD_IDENTITY_NAME}" --query clientId -o tsv
  )"
  workload_principal_id="$(
    az identity show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${AKS_WORKLOAD_IDENTITY_NAME}" --query principalId -o tsv
  )"
  storage_id="$(
    az storage account show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${STORAGE_ACCOUNT_NAME}" --query id -o tsv
  )"

  existing_issuer="$(
    az identity federated-credential show \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --identity-name "${AKS_WORKLOAD_IDENTITY_NAME}" \
      --name "aks-${AKS_NAMESPACE}-${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}" \
      --query issuer -o tsv 2>/dev/null || true
  )"
  if [[ -n "${existing_issuer}" && "${existing_issuer}" != "${issuer}" ]]; then
    az identity federated-credential delete \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --identity-name "${AKS_WORKLOAD_IDENTITY_NAME}" \
      --name "aks-${AKS_NAMESPACE}-${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}" \
      --yes --output none
    existing_issuer=""
  fi
  if [[ -z "${existing_issuer}" ]]; then
    az identity federated-credential create \
      --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --identity-name "${AKS_WORKLOAD_IDENTITY_NAME}" \
      --name "aks-${AKS_NAMESPACE}-${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}" \
      --issuer "${issuer}" \
      --subject "system:serviceaccount:${AKS_NAMESPACE}:${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}" \
      --audiences api://AzureADTokenExchange --output none
  fi

  infra_ensure_role_assignment "${storage_id}" "Storage Blob Data Contributor" \
    "${workload_principal_id}"
  printf 'AKS_WORKLOAD_IDENTITY_CLIENT_ID=%s\n' "${workload_client_id}"
}

infra_provision() {
  local acr_id
  local cluster_principal_id
  local resource_group_id
  local vnet_id

  infra_preflight
  infra_ensure_providers
  resource_group_id="$(
    az group show --subscription "${SUBSCRIPTION_ID}" \
      --name "${RESOURCE_GROUP}" --query id -o tsv 2>/dev/null || true
  )"
  if [[ -z "${resource_group_id}" ]]; then
    az group create --subscription "${SUBSCRIPTION_ID}" \
      --name "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --tags workload=mip3d-bone-ft managedBy=azure-cli --output none
  fi

  if ! az network vnet show --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" --name "${AKS_VNET_NAME}" \
    --only-show-errors >/dev/null 2>&1; then
    az network vnet create --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --location "${AKS_REGION}" \
      --name "${AKS_VNET_NAME}" \
      --address-prefixes "${AKS_VNET_ADDRESS_SPACE}" --output none
  fi

  export AKS_API_SUBNET_ID
  export AKS_USER_NODE_SUBNET_ID
  export AKS_SYSTEM_NODE_SUBNET_ID
  export AKS_PRIVATE_ENDPOINT_SUBNET_ID
  AKS_API_SUBNET_ID="$(
    infra_ensure_subnet "${AKS_API_SUBNET_NAME}" "${AKS_API_SUBNET_PREFIX}" \
      Microsoft.ContainerService/managedClusters
  )"
  AKS_USER_NODE_SUBNET_ID="$(
    infra_ensure_subnet "${AKS_USER_NODE_SUBNET_NAME}" \
      "${AKS_USER_NODE_SUBNET_PREFIX}"
  )"
  AKS_SYSTEM_NODE_SUBNET_ID="$(
    infra_ensure_subnet "${AKS_SYSTEM_NODE_SUBNET_NAME}" \
      "${AKS_SYSTEM_NODE_SUBNET_PREFIX}"
  )"
  AKS_PRIVATE_ENDPOINT_SUBNET_ID="$(
    infra_ensure_subnet "${AKS_PRIVATE_ENDPOINT_SUBNET_NAME}" \
      "${AKS_PRIVATE_ENDPOINT_SUBNET_PREFIX}"
  )"

  infra_ensure_identity "${AKS_CLUSTER_IDENTITY_NAME}"
  infra_ensure_identity "${AKS_WORKLOAD_IDENTITY_NAME}"
  vnet_id="$(
    az network vnet show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" --name "${AKS_VNET_NAME}" \
      --query id -o tsv
  )"
  cluster_principal_id="$(
    az identity show --subscription "${SUBSCRIPTION_ID}" \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${AKS_CLUSTER_IDENTITY_NAME}" --query principalId -o tsv
  )"
  infra_ensure_role_assignment "${vnet_id}" "Network Contributor" \
    "${cluster_principal_id}"
  # Allow RBAC propagation before AKS uses the cluster identity on the VNet.
  sleep 30
  export AKS_VNET_ID="${vnet_id}"

  acr_id="$(infra_ensure_registry)"
  infra_ensure_storage
  infra_ensure_cluster "${acr_id}"
  infra_ensure_workload_identity
  "${AKS_ROOT_DIR}/scripts/aks-operators.sh" install
}

action="${1:-preflight}"
case "${action}" in
  preflight)
    infra_preflight
    ;;
  provision|deploy)
    infra_provision
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
