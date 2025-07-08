#!/bin/bash

set -e

source .env

echo "Using resource group: ${RESOURCE_GROUP}"
echo "Using workspace name: ${WORKSPACE_NAME}"

az ml environment create \
    --file envs/finetune_env.yaml \
    --resource-group ${RESOURCE_GROUP} \
    --workspace-name ${WORKSPACE_NAME}