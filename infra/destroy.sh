#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AKS_ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../scripts/aks-common.sh
source "${AKS_ROOT_DIR}/scripts/aks-common.sh"
aks_load_env

if [[ "${1:-}" != "--yes" ]]; then
  cat >&2 <<EOF
This permanently deletes the resource group ${RESOURCE_GROUP:-<unset>}.
Run '$0 --yes' to confirm.
EOF
  exit 2
fi

aks_select_subscription
aks_require_value RESOURCE_GROUP "${RESOURCE_GROUP:-}"
if az group exists --subscription "${SUBSCRIPTION_ID}" \
  --name "${RESOURCE_GROUP}" | grep -qx true; then
  az group delete --subscription "${SUBSCRIPTION_ID}" \
    --name "${RESOURCE_GROUP}" --yes
else
  printf 'Resource group does not exist: %s\n' "${RESOURCE_GROUP}"
fi
