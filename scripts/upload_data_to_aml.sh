#!/usr/bin/env bash
# Run from the root of the repository

set -e

source .env
az account set --subscription $SUBSCRIPTION_ID
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

export BLOB_NAME="raw/TotalSegmentator_v201.zip"

# Get the storage account and container details for the datastore
STORAGE_ACCOUNT=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "account_name" -o tsv)
CONTAINER_NAME=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "container_name" -o tsv)

# Use azcopy to upload the file
exp_date=$(date -u -d "+10 days" +%Y-%m-%dT%H:%MZ)
sas=$(az storage blob generate-sas \
  --account-name $STORAGE_ACCOUNT \
  --container-name $CONTAINER_NAME \
  --name $BLOB_NAME \
  --permissions cw \
  --expiry $exp_date \
  -o tsv)

azcopy copy \
  "data/TotalSegmentator_v201.zip" \
  "https://${STORAGE_ACCOUNT}.blob.core.windows.net/${CONTAINER_NAME}/${BLOB_NAME}?${sas}" \
  --overwrite=true

# Register the uploaded blob as an Azure ML dataset
az ml data create \
  --name        totalsegmentator_v201_raw \
  --resource-group $RESOURCE_GROUP \
  --workspace   $WORKSPACE_NAME \
  --subscription $SUBSCRIPTION_ID \
  --type        uri_file \
  --path "azureml://datastores/${AZUREML_DATASTORE}/paths/${BLOB_NAME}" \
  --description "Full dataset from TotalSegmentator v201"

### Cleanup Local (optional)
# rm data/TotalSegmentator_dataset_v201.zip