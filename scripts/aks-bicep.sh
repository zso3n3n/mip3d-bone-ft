#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

action="${1:-what-if}"
if (( $# > 0 )); then
  shift
fi

aks_require_value AKS_SUBSCRIPTION_ID "${AKS_SUBSCRIPTION_ID:-}"
aks_require_value AKS_BICEP_DEPLOYMENT_NAME "${AKS_BICEP_DEPLOYMENT_NAME:-}"
aks_require_file AKS_BICEP_TEMPLATE "${AKS_BICEP_TEMPLATE:-}"
aks_require_command az

parameters=()
if [[ -n "${AKS_BICEP_PARAMETERS_FILE:-}" ]]; then
  aks_require_file AKS_BICEP_PARAMETERS_FILE "${AKS_BICEP_PARAMETERS_FILE}"
  if [[ "${AKS_BICEP_PARAMETERS_FILE}" == *.json ]]; then
    parameters=(--parameters "@${AKS_BICEP_PARAMETERS_FILE}")
  else
    parameters=(--parameters "${AKS_BICEP_PARAMETERS_FILE}")
  fi
fi

az account set --subscription "${AKS_SUBSCRIPTION_ID}"

scope="${AKS_BICEP_SCOPE:-subscription}"
case "${scope}" in
  subscription|sub)
    aks_require_value AKS_REGION "${AKS_REGION:-}"
    cli_scope=(sub)
    scope_arguments=(--location "${AKS_REGION}")
    ;;
  resource-group|group)
    aks_require_value AKS_RESOURCE_GROUP "${AKS_RESOURCE_GROUP:-}"
    cli_scope=(group)
    scope_arguments=(--resource-group "${AKS_RESOURCE_GROUP}")
    ;;
  *)
    aks_die "AKS_BICEP_SCOPE must be subscription or resource-group."
    ;;
esac

case "${action}" in
  what-if) cli_action=what-if ;;
  deploy) cli_action=create ;;
  *) aks_die "Usage: $0 {what-if|deploy} [additional az arguments]" ;;
esac

az deployment "${cli_scope[@]}" "${cli_action}" \
  --subscription "${AKS_SUBSCRIPTION_ID}" \
  "${scope_arguments[@]}" \
  --name "${AKS_BICEP_DEPLOYMENT_NAME}" \
  --template-file "${AKS_BICEP_TEMPLATE}" \
  "${parameters[@]}" \
  "$@"
