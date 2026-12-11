#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

action="${1:-upload-model}"
if (( $# > 0 )); then
  shift
fi

aks_require_value TENANT_ID "${TENANT_ID:-}"
aks_require_value STORAGE_ACCOUNT_NAME "${STORAGE_ACCOUNT_NAME:-}"
aks_require_command azcopy

login_type="${AKS_AZCOPY_LOGIN_TYPE:-AZCLI}"
case "${login_type}" in
  AZCLI)
    aks_require_command az
    export AZCOPY_TENANT_ID="${TENANT_ID}"
    export AZCOPY_AUTO_LOGIN_TYPE=AZCLI
    azcopy login --login-type=AZCLI
    ;;
  MSI)
    aks_require_value AKS_WORKLOAD_IDENTITY_CLIENT_ID \
      "${AKS_WORKLOAD_IDENTITY_CLIENT_ID:-}"
    export AZCOPY_TENANT_ID="${TENANT_ID}"
    export AZCOPY_AUTO_LOGIN_TYPE=MSI
    export AZCOPY_MSI_CLIENT_ID="${AKS_WORKLOAD_IDENTITY_CLIENT_ID}"
    azcopy login \
      --login-type=MSI \
      --identity-client-id="${AKS_WORKLOAD_IDENTITY_CLIENT_ID}"
    ;;
  *)
    aks_die "AKS_AZCOPY_LOGIN_TYPE must be AZCLI or MSI."
    ;;
esac

case "${action}" in
  upload-model)
    source_path="${AKS_MODEL_UPLOAD_SOURCE:-${AKS_ROOT_DIR}/model/MedImageParse3D/mlflow_model_folder/artifacts/checkpoints/3Dseg_amos_focal20.safetensors}"
    blob_path="${AKS_MODEL_UPLOAD_PATH:-base/mip3d-base-checkpoint.safetensors}"
    aks_require_file AKS_MODEL_UPLOAD_SOURCE "${source_path}"
    blob_base="https://${STORAGE_ACCOUNT_NAME}.blob.core.windows.net/models"
    azcopy copy \
      "${source_path}" \
      "${blob_base}/${blob_path#/}" \
      --from-to=LocalBlob \
      --recursive=false \
      --overwrite="${AKS_AZCOPY_OVERWRITE:-true}" \
      "$@"
    ;;
  *)
    aks_die "Usage: $0 {upload-model} [source] [destination] [additional azcopy arguments]"
    ;;
esac
