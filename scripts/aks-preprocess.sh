#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

action="${1:-submit}"
if (( $# > 0 )); then
  shift
fi
job_name="${1:-${AKS_JOB_NAME:-}}"

case "${action}" in
  submit)
    job_name="${job_name:-$(aks_default_job_name preprocess)}"
    aks_validate_k8s_name AKS_JOB_NAME "${job_name}"
    export AKS_JOB_NAME="${job_name}"
    aks_configure_kubectl
    manifest="${AKS_JOB_MANIFEST:-}"
    if [[ -z "${manifest}" || ! -f "${manifest}" ]]; then
      manifest="$("${SCRIPT_DIR}/aks-render-manifest.sh" preprocess)"
    fi
    aks_require_file AKS_JOB_MANIFEST "${manifest}"
    aks_assert_no_placeholders "${manifest}"
    kubectl apply --namespace "${AKS_NAMESPACE}" --filename "${manifest}"
    kubectl get job --namespace "${AKS_NAMESPACE}" "${job_name}" -o wide
    ;;
  wait)
    aks_require_value AKS_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_JOB_NAME "${job_name}"
    aks_configure_kubectl
    aks_require_integer AKS_WAIT_TIMEOUT_SECONDS "${AKS_WAIT_TIMEOUT_SECONDS:-3600}"
    aks_require_integer AKS_WAIT_POLL_SECONDS "${AKS_WAIT_POLL_SECONDS:-15}"
    kubectl get job --namespace "${AKS_NAMESPACE}" "${job_name}" >/dev/null
    deadline=$((SECONDS + AKS_WAIT_TIMEOUT_SECONDS))
    while (( SECONDS < deadline )); do
      conditions="$(kubectl get job --namespace "${AKS_NAMESPACE}" "${job_name}" \
        -o 'jsonpath={range .status.conditions[*]}{.type}={.status}{"\n"}{end}')"
      if grep -q '^Complete=True$' <<< "${conditions}"; then
        printf 'Preprocessing job %s completed.\n' "${job_name}"
        exit 0
      fi
      if grep -q '^Failed=True$' <<< "${conditions}"; then
        aks_die "Preprocessing job failed: ${job_name}"
      fi
      sleep "${AKS_WAIT_POLL_SECONDS}"
    done
    aks_die "Timed out waiting for preprocessing job: ${job_name}"
    ;;
  logs)
    aks_require_value AKS_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_JOB_NAME "${job_name}"
    aks_configure_kubectl
    follow=()
    [[ "${AKS_LOG_FOLLOW:-false}" == "true" ]] && follow+=(--follow)
    kubectl logs \
      --namespace "${AKS_NAMESPACE}" \
      "job/${job_name}" \
      --all-containers=true \
      --prefix=true \
      --tail="${AKS_LOG_TAIL:-500}" \
      "${follow[@]}"
    ;;
  cancel)
    aks_require_value AKS_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_JOB_NAME "${job_name}"
    aks_configure_kubectl
    kubectl delete job \
      --namespace "${AKS_NAMESPACE}" \
      "${job_name}" \
      --ignore-not-found=true
    ;;
  *)
    aks_die "Usage: $0 {submit|wait|logs|cancel} [job-name]"
    ;;
esac
