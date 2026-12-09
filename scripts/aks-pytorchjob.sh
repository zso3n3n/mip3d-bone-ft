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
job_name="${1:-${AKS_PYTORCH_JOB_NAME:-${AKS_JOB_NAME:-}}}"

case "${action}" in
  submit)
    job_name="${job_name:-$(aks_default_job_name finetune)}"
    aks_validate_k8s_name AKS_PYTORCH_JOB_NAME "${job_name}"
    export AKS_JOB_NAME="${job_name}"
    aks_configure_kubectl
    manifest="${AKS_PYTORCH_JOB_MANIFEST:-${AKS_JOB_MANIFEST:-}}"
    if [[ -z "${manifest}" || ! -f "${manifest}" ]]; then
      manifest="$("${SCRIPT_DIR}/aks-render-manifest.sh" pytorchjob)"
    fi
    aks_require_file AKS_PYTORCH_JOB_MANIFEST "${manifest}"
    aks_assert_no_placeholders "${manifest}"
    kubectl apply --namespace "${AKS_NAMESPACE}" --filename "${manifest}"
    kubectl get pytorchjob --namespace "${AKS_NAMESPACE}" "${job_name}" -o wide
    ;;
  status)
    aks_require_value AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_configure_kubectl
    kubectl get pytorchjob \
      --namespace "${AKS_NAMESPACE}" \
      "${job_name}" \
      -o yaml
    ;;
  logs)
    aks_require_value AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_configure_kubectl
    follow=()
    [[ "${AKS_LOG_FOLLOW:-false}" == "true" ]] && follow+=(--follow)
    kubectl logs \
      --namespace "${AKS_NAMESPACE}" \
      --selector="training.kubeflow.org/job-name=${job_name}" \
      --all-containers=true \
      --prefix=true \
      --max-log-requests=100 \
      --tail="${AKS_LOG_TAIL:-500}" \
      "${follow[@]}"
    ;;
  cancel)
    aks_require_value AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_validate_k8s_name AKS_PYTORCH_JOB_NAME "${job_name}"
    aks_configure_kubectl
    kubectl delete pytorchjob \
      --namespace "${AKS_NAMESPACE}" \
      "${job_name}" \
      --ignore-not-found=true
    ;;
  *)
    aks_die "Usage: $0 {submit|status|logs|cancel} [job-name]"
    ;;
esac
