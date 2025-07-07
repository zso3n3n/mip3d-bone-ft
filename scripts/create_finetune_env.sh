#!/bin/bash

set -e

source .env
az ml environment create \
    --file envs/finetune_env.yaml \
    --resource-group ${RESOURCE_GROUP} \
    --workspace-name ${WORKSPACE_NAME}