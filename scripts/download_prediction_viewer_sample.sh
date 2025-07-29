#!/usr/bin/env bash
source .env
set -e

az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

JOB_NAME="${1:-}"
EPOCH="${2:-}"

# Set output directory
OUTPUT_DIR="data/pred_viewer/${JOB_NAME}"
mkdir -p "$OUTPUT_DIR"

# Download the 'output' directory from the Azure ML job using Azure CLI v2
echo "Downloading output files for job: $JOB_NAME and Epoch $EPOCH"

CONTAINER_NAME=$(az ml datastore show --name "${AZUREML_DATASTORE}" --query "container_name" -o tsv)
STORAGE_URI="https://${STORAGE_ACCOUNT_NAME}.blob.core.windows.net/${CONTAINER_NAME}/${JOB_NAME}/preds/epoch_${EPOCH}/"

exp_date=$(date -u -d "+10 days" +%Y-%m-%dT%H:%MZ)
sas=$(az storage container generate-sas \
  --account-name $STORAGE_ACCOUNT_NAME \
  --name $CONTAINER_NAME \
  --permissions lr \
  --expiry $exp_date \
  -o tsv)

echo "Downloading from $STORAGE_URI to $OUTPUT_DIR"
azcopy copy "$STORAGE_URI?${sas}" "$OUTPUT_DIR" --recursive

# USAGE: ./scripts/download_prediction_viewer_sample.sh <job_name> <epoch>