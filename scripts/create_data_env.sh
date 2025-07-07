#!/usr/bin/env bash
set -e

source .env
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

### Create AzureML environment (if not exists)
az ml environment create -f envs/data_prep_env.yaml