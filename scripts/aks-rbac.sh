#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

action="${1:-check}"
if (( $# > 0 )); then
  shift
fi

aks_select_subscription
aks_require_value RESOURCE_GROUP "${RESOURCE_GROUP:-}"
aks_require_value AKS_CLUSTER_NAME "${AKS_CLUSTER_NAME:-}"
aks_require_value AKS_NAMESPACE "${AKS_NAMESPACE:-}"

assignee="${1:-${AKS_RBAC_ASSIGNEE:-}}"
if [[ -z "${assignee}" ]]; then
  assignee="$(az account show --query user.name -o tsv)"
fi
aks_require_value AKS_RBAC_ASSIGNEE "${assignee}"

aks_id="$(az aks show \
  --subscription "${SUBSCRIPTION_ID}" \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${AKS_CLUSTER_NAME}" \
  --query id \
  --output tsv)"
namespace_scope="${aks_id}/namespaces/${AKS_NAMESPACE}"
reader_role="Azure Kubernetes Service RBAC Reader"

case "${action}" in
  grant-reader)
    az role assignment create \
      --subscription "${SUBSCRIPTION_ID}" \
      --assignee "${assignee}" \
      --role "${reader_role}" \
      --scope "${namespace_scope}" \
      --output json
    printf 'Granted %s at namespace scope %s.\n' "${reader_role}" "${namespace_scope}"
    ;;
  check)
    assignments="$(az role assignment list \
      --subscription "${SUBSCRIPTION_ID}" \
      --assignee "${assignee}" \
      --scope "${namespace_scope}" \
      --query "[?roleDefinitionName=='${reader_role}']" \
      --output json)"
    printf '%s\n' "${assignments}"
    [[ "${assignments}" != "[]" ]] ||
      aks_die "${assignee} does not have ${reader_role} at ${namespace_scope}."
    ;;
  revoke-reader)
    az role assignment delete \
      --subscription "${SUBSCRIPTION_ID}" \
      --assignee "${assignee}" \
      --role "${reader_role}" \
      --scope "${namespace_scope}"
    printf 'Revoked %s at namespace scope %s.\n' "${reader_role}" "${namespace_scope}"
    ;;
  *)
    aks_die "Usage: $0 {grant-reader|check|revoke-reader} [assignee]"
    ;;
esac
