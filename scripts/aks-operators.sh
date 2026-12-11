#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AKS_ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

AKS_KUEUE_VERSION="${AKS_KUEUE_VERSION:-v0.19.16}"
AKS_TRAINING_OPERATOR_VERSION="${AKS_TRAINING_OPERATOR_VERSION:-v1.8.1}"

[[ "${AKS_KUEUE_VERSION}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
  aks_die "AKS_KUEUE_VERSION must be a semantic version tag."
[[ "${AKS_TRAINING_OPERATOR_VERSION}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
  aks_die "AKS_TRAINING_OPERATOR_VERSION must be a semantic version tag."

case "${1:-install}" in
  install)
    aks_configure_kubectl
    aks_require_command git

    kubectl apply --server-side -k \
      "github.com/kubeflow/training-operator.git/manifests/overlays/standalone?ref=${AKS_TRAINING_OPERATOR_VERSION}"
    kubectl wait --for=condition=Established \
      customresourcedefinition/pytorchjobs.kubeflow.org \
      --timeout=300s
    kubectl rollout status deployment/training-operator \
      --namespace=kubeflow --timeout=300s

    kubectl apply --server-side \
      -f "https://github.com/kubernetes-sigs/kueue/releases/download/${AKS_KUEUE_VERSION}/manifests.yaml"
    kubectl apply -f "${AKS_ROOT_DIR}/k8s/infra/kueue-config.yaml"
    kubectl rollout restart deployment/kueue-controller-manager \
      --namespace=kueue-system
    kubectl rollout status deployment/kueue-controller-manager \
      --namespace=kueue-system --timeout=300s
    ;;
  -h|--help|help)
    cat <<'EOF'
Usage: scripts/aks-operators.sh [install]

Install the versions pinned by AKS_TRAINING_OPERATOR_VERSION and
AKS_KUEUE_VERSION, then enable Kueue's PyTorchJob integration.
EOF
    ;;
  *)
    aks_die "Usage: $0 [install]"
    ;;
esac
