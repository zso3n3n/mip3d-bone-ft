#!/usr/bin/env bash
# Run from the root of the repository

set -e

export REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
source "$REPO_ROOT"/.env

export SRC_URL="https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
export BLOB_NAME="raw/TotalSegmentator_v201.zip"

### download fine-tuning dataset to local
wget "$SRC_URL" -O data/TotalSegmentator_v201.zip # This is ~23 GB

### Create container (only if it doesn't exist)
# az storage container create --name $CONTAINER --account-name $AZURE_STORAGE_ACCOUNT --auth-mode login

### copy data to Azure Blob Storage
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

az ml data create \
  --name        totalsegmentator_v201_raw \
  --datastore   $AZUREML_DATASTORE \
  --resource-group $RESOURCE_GROUP \
  --workspace   $WORKSPACE_NAME \
  --version     1 \
  --type        uri_file \
  --path        data/TotalSegmentator_v201.zip \
  --description "Full dataset from TotalSegmentator v201"


### Cleanup Local
# rm data/Totalsegmentator_dataset_v201.zip