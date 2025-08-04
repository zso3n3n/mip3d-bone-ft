#!/bin/bash

# Fine-tuning script for MedImageParse3D bone segmentation
# This script submits a multi-node FSDP training job to AzureML using CLI

source .env
set -e

az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

echo "Configuration:"
echo "  - Subscription: ${SUBSCRIPTION_ID}"
echo "  - Resource Group: ${RESOURCE_GROUP}"
echo "  - Workspace: ${WORKSPACE_NAME}"
echo "  - Compute Cluster: ${AZUREML_GPU_CLUSTER}"

echo "=== MedImageParse3D Bone Segmentation Fine-tuning ==="

# Submit the training job using CLI
JOB_NAME="mip3d-bone-ft-$(date +%Y%m%d%H%M%S)"
echo "JOB NAME: ${JOB_NAME}"

az ml job create \
    --file src/finetune/ft_job.yaml \
    --resource-group ${RESOURCE_GROUP} \
    --workspace-name ${WORKSPACE_NAME} \
    --name ${JOB_NAME} \
    --set compute=${AZUREML_GPU_CLUSTER} \
    --set outputs.output_dir.path="azureml://datastores/${AZUREML_DATASTORE}/paths/${JOB_NAME}" \
    --set environment_variables.AZUREML_JOB_NAME="${JOB_NAME}"