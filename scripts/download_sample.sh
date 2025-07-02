#!/usr/bin/env bash
source .env
set -e

DATA_ASSET_NAME="${1:-}"
SAMPLE="${2:-}"

###############################################################################
# 1. Resolve data asset path
###############################################################################
ASSET_PATH=$(az ml data show --name "$DATA_ASSET_NAME" --label latest --query "path" -o tsv)

STORAGE_ACCOUNT=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "account_name" -o tsv)
CONTAINER_NAME=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "container_name" -o tsv)
REMOTE_PREFIX=${ASSET_PATH##*/paths/}

###############################################################################
# 2. Build URLs and create local directory
###############################################################################
# The prefix for the specific sample subfolder to download
LOCAL_DIR="data/tmp_viewer"

mkdir -p "$LOCAL_DIR"

# The full source URI for azcopy
SOURCE_URI="https://${STORAGE_ACCOUNT}.blob.core.windows.net/${CONTAINER_NAME}/${REMOTE_PREFIX}${SAMPLE}"

echo "Preparing to copy from: ${SOURCE_URI} --> ${LOCAL_DIR}"

###############################################################################
# 3. Generate SAS token and execute azcopy
###############################################################################
# Generate a SAS token for the container with read and list permissions
# It's valid for 1 hour
SAS_TOKEN=$(az storage container generate-sas \
  --account-name $STORAGE_ACCOUNT \
  --name $CONTAINER_NAME \
  --permissions rl \
  --expiry $(date -u -d "1 hour" '+%Y-%m-%dT%H:%MZ') \
  -o tsv)

# Use azcopy to download the directory recursively
azcopy copy \
  "${SOURCE_URI}?${SAS_TOKEN}" \
  "${LOCAL_DIR}" \
  --recursive=true

echo "✔ Files are now in ${LOCAL_DIR}"