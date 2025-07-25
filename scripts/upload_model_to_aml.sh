#!/bin/bash

set -e

source .env
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

# Upload base model to AzureML
az ml data create \
    --resource-group ${RESOURCE_GROUP} \
    --workspace-name ${WORKSPACE_NAME} \
    --name "mip3d-base-checkpoint" \
    --description "MedImageParse3D base model checkpoint (3Dseg_amos_focal20.safetensors)" \
    --type "uri_file" \
    --path "model/MedImageParse3D/mlflow_model_folder/artifacts/checkpoints/3Dseg_amos_focal20.safetensors"

az role assignment create \
  --assignee zacksoenen@microsoft.com \
  --role "Storage Blob Data Contributor" \
  --scope /subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RESOURCE_GROUP/providers/Microsoft.Storage/storageAccounts/$STORAGE_ACCOUNT_NAME