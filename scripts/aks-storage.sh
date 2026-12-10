#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

action="${1:-upload}"
if (( $# > 0 )); then
  shift
fi

aks_require_value AKS_TENANT_ID "${AKS_TENANT_ID:-}"
aks_require_value AKS_STORAGE_ACCOUNT "${AKS_STORAGE_ACCOUNT:-}"
aks_require_command azcopy

login_type="${AKS_AZCOPY_LOGIN_TYPE:-AZCLI}"
case "${login_type}" in
  AZCLI)
    aks_require_command az
    export AZCOPY_TENANT_ID="${AKS_TENANT_ID}"
    export AZCOPY_AUTO_LOGIN_TYPE=AZCLI
    azcopy login --login-type=AZCLI
    ;;
  MSI)
    aks_require_value AKS_WORKLOAD_IDENTITY_CLIENT_ID \
      "${AKS_WORKLOAD_IDENTITY_CLIENT_ID:-}"
    export AZCOPY_TENANT_ID="${AKS_TENANT_ID}"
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
  upload)
    container="${AKS_STORAGE_CONTAINER:-}"
    aks_require_value AKS_STORAGE_CONTAINER "${container}"
    blob_base="https://${AKS_STORAGE_ACCOUNT}.blob.core.windows.net/${container}"
    source_path="${1:-${AKS_STORAGE_UPLOAD_SOURCE:-}}"
    blob_path="${2:-${AKS_STORAGE_UPLOAD_PATH:-}}"
    if (( $# > 0 )); then
      shift
    fi
    if (( $# > 0 )); then
      shift
    fi
    aks_require_value AKS_STORAGE_UPLOAD_SOURCE "${source_path}"
    aks_require_value AKS_STORAGE_UPLOAD_PATH "${blob_path}"
    [[ -e "${source_path}" ]] ||
      aks_die "AKS_STORAGE_UPLOAD_SOURCE does not exist: ${source_path}"

    recursive=false
    [[ -d "${source_path}" ]] && recursive=true
    azcopy copy \
      "${source_path}" \
      "${blob_base}/${blob_path#/}" \
      --from-to=LocalBlob \
      --recursive="${recursive}" \
      --overwrite="${AKS_AZCOPY_OVERWRITE:-true}" \
      "$@"
    ;;
  upload-data)
    source_path="${AKS_STORAGE_UPLOAD_SOURCE:-${AKS_ROOT_DIR}/data/TotalSegmentator_v201.zip}"
    blob_path="${AKS_STORAGE_UPLOAD_PATH:-TotalSegmentator_v201.zip}"
    aks_require_file AKS_STORAGE_UPLOAD_SOURCE "${source_path}"
    blob_base="https://${AKS_STORAGE_ACCOUNT}.blob.core.windows.net/raw"
    azcopy copy \
      "${source_path}" \
      "${blob_base}/${blob_path#/}" \
      --from-to=LocalBlob \
      --recursive=false \
      --overwrite="${AKS_AZCOPY_OVERWRITE:-true}" \
      "$@"
    ;;
  upload-model)
    source_path="${AKS_MODEL_UPLOAD_SOURCE:-${AKS_ROOT_DIR}/model/MedImageParse3D/mlflow_model_folder/artifacts/checkpoints/3Dseg_amos_focal20.safetensors}"
    blob_path="${AKS_MODEL_UPLOAD_PATH:-base/mip3d-base-checkpoint.safetensors}"
    aks_require_file AKS_MODEL_UPLOAD_SOURCE "${source_path}"
    blob_base="https://${AKS_STORAGE_ACCOUNT}.blob.core.windows.net/models"
    azcopy copy \
      "${source_path}" \
      "${blob_base}/${blob_path#/}" \
      --from-to=LocalBlob \
      --recursive=false \
      --overwrite="${AKS_AZCOPY_OVERWRITE:-true}" \
      "$@"
    ;;
  download)
    container="${AKS_STORAGE_CONTAINER:-}"
    aks_require_value AKS_STORAGE_CONTAINER "${container}"
    blob_base="https://${AKS_STORAGE_ACCOUNT}.blob.core.windows.net/${container}"
    blob_path="${1:-${AKS_ARTIFACT_REMOTE_PATH:-}}"
    output_path="${2:-${AKS_ARTIFACT_OUTPUT_DIR:-${AKS_ROOT_DIR}/artifacts/aks}}"
    if (( $# > 0 )); then
      shift
    fi
    if (( $# > 0 )); then
      shift
    fi
    aks_require_value AKS_ARTIFACT_REMOTE_PATH "${blob_path}"
    aks_require_value AKS_ARTIFACT_OUTPUT_DIR "${output_path}"
    mkdir -p "${output_path}"

    azcopy copy \
      "${blob_base}/${blob_path#/}" \
      "${output_path}" \
      --from-to=BlobLocal \
      --recursive=true \
      --overwrite="${AKS_AZCOPY_OVERWRITE:-true}" \
      "$@"
    ;;
  *)
    aks_die "Usage: $0 {upload|upload-data|upload-model|download} [source] [destination] [additional azcopy arguments]"
    ;;
esac
