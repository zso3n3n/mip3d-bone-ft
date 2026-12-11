#!/usr/bin/env bash

set -euo pipefail

AKS_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly AKS_ROOT_DIR

aks_die() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

aks_is_placeholder() {
  local value="$1"
  local normalized="${value,,}"

  [[ -z "${value}" ]] ||
    [[ "${value}" =~ ^\<.*\>$ ]] ||
    [[ "${value}" =~ ^(your|replace|example)- ]] ||
    [[ "${normalized}" == "replace" ]] ||
    [[ "${normalized}" == "replace_me" ]] ||
    [[ "${normalized}" == "changeme" ]] ||
    [[ "${normalized}" == *"example.invalid"* ]] ||
    [[ "${value}" == *"{{"* ]] ||
    [[ "${value}" == *"}}"* ]] ||
    [[ "${value}" == *'${'* ]]
}

aks_require_value() {
  local name="$1"
  local value="${2-}"

  if aks_is_placeholder "${value}"; then
    aks_die "${name} is required and must not be empty or contain a placeholder."
  fi
}

aks_require_file() {
  local name="$1"
  local path="${2-}"

  aks_require_value "${name}" "${path}"
  [[ -f "${path}" ]] || aks_die "${name} does not point to a file: ${path}"
}

aks_require_dir() {
  local name="$1"
  local path="${2-}"

  aks_require_value "${name}" "${path}"
  [[ -d "${path}" ]] || aks_die "${name} does not point to a directory: ${path}"
}

aks_require_command() {
  command -v "$1" >/dev/null 2>&1 || aks_die "Required command is not installed: $1"
}

aks_require_integer() {
  local name="$1"
  local value="${2-}"

  [[ "${value}" =~ ^[1-9][0-9]*$ ]] ||
    aks_die "${name} must be a positive integer; received: ${value:-<empty>}"
}

aks_validate_k8s_name() {
  local name="$1"
  local value="$2"

  [[ "${value}" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]] ||
    aks_die "${name} must be a lowercase Kubernetes DNS name: ${value}"
  (( ${#value} <= 63 )) || aks_die "${name} must contain no more than 63 characters."
}

aks_load_env() {
  local env_file="${ENV_FILE:-${AKS_ROOT_DIR}/.env}"

  if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi

  : "${AKS_NAMESPACE:=mip3d-bone-ft}"
  : "${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT:=mip3d-workload}"
}

aks_select_subscription() {
  aks_require_command az
  aks_require_value SUBSCRIPTION_ID "${SUBSCRIPTION_ID:-}"
  az account set --subscription "${SUBSCRIPTION_ID}"
}

aks_configure_kubectl() {
  aks_require_value SUBSCRIPTION_ID "${SUBSCRIPTION_ID:-}"
  aks_require_value RESOURCE_GROUP "${RESOURCE_GROUP:-}"
  aks_require_value AKS_CLUSTER_NAME "${AKS_CLUSTER_NAME:-}"
  aks_require_value AKS_REGION "${AKS_REGION:-}"
  aks_require_command az
  aks_require_command kubectl

  az account set --subscription "${SUBSCRIPTION_ID}"
  az aks get-credentials \
    --subscription "${SUBSCRIPTION_ID}" \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${AKS_CLUSTER_NAME}" \
    --overwrite-existing
  kubectl config set-context \
    --current \
    --namespace="${AKS_NAMESPACE}" >/dev/null
}

aks_yaml_quote() {
  local value="$1"

  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//$'\n'/\\n}"
  printf '%s' "${value}"
}

aks_assert_no_placeholders() {
  local path="$1"

  if grep -nE \
    '<[A-Za-z][^>]*>|\{\{[^}]+\}\}|REPLACE(_[A-Z0-9_]+)?|example\.invalid|\$\{(AKS_[A-Z0-9_]+|TENANT_ID|SUBSCRIPTION_ID|RESOURCE_GROUP)\}' \
    "${path}" >&2; then
    aks_die "Rendered manifest still contains unresolved placeholders: ${path}"
  fi
}

aks_default_job_name() {
  local prefix="$1"
  local timestamp

  timestamp="$(date -u +%Y%m%d-%H%M%S)"
  printf '%s-%s\n' "${prefix}" "${timestamp}"
}
