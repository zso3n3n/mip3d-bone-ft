#!/usr/bin/env bash
# Run from the root of the repository

source .env

export SRC_URL="https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
export BLOB_NAME="raw/TotalSegmentator_v201.zip"

### download fine-tuning dataset to local
wget "$SRC_URL" -O data/TotalSegmentator_v201.zip # This is ~23 GB

### copy data to Azure Blob Storage using azcopy
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

# Set Azure subscription context
az account set --subscription $SUBSCRIPTION_ID

# Get the storage account and container details for the datastore
STORAGE_ACCOUNT=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "account_name" -o tsv)
CONTAINER_NAME=$(az ml datastore show --name $AZUREML_DATASTORE --resource-group $RESOURCE_GROUP --workspace-name $WORKSPACE_NAME --subscription $SUBSCRIPTION_ID --query "container_name" -o tsv)

# Use azcopy to upload the file
sas=$(az storage blob generate-sas \
  --account-name $STORAGE_ACCOUNT \
  --container-name $CONTAINER_NAME \
  --name $BLOB_NAME \
  --permissions cw \
  --expiry 2025-08-01 \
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

### Cleanup Local
# rm data/TotalSegmentator_dataset_v201.zip