#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

aks_require_value SUBSCRIPTION_ID "${SUBSCRIPTION_ID:-}"
aks_require_value RESOURCE_GROUP "${RESOURCE_GROUP:-}"
aks_require_value ACR_NAME "${ACR_NAME:-}"
aks_require_value AKS_IMAGE_REPOSITORY "${AKS_IMAGE_REPOSITORY:-}"
aks_require_value AKS_IMAGE_TAG "${AKS_IMAGE_TAG:-}"
aks_require_dir AKS_BUILD_CONTEXT "${AKS_BUILD_CONTEXT:-${AKS_ROOT_DIR}}"
aks_require_command az

build_context="${AKS_BUILD_CONTEXT:-${AKS_ROOT_DIR}}"
dockerfile="${AKS_DOCKERFILE:-${build_context}/Dockerfile}"
aks_require_file AKS_DOCKERFILE "${dockerfile}"
aks_select_subscription

az acr build \
  --subscription "${SUBSCRIPTION_ID}" \
  --resource-group "${RESOURCE_GROUP}" \
  --registry "${ACR_NAME}" \
  --image "${AKS_IMAGE_REPOSITORY}:${AKS_IMAGE_TAG}" \
  --file "${dockerfile}" \
  "${build_context}" \
  "$@"
