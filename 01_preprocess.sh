#!/usr/bin/env bash

source .env
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

### Create AzureML environment (if not exists)
az ml environment create -f envs/data_prep_env.yaml

export JOB_NAME=ksh-parallel-job-$(date +"%Y%m%d%H%M%S")

## Run AzureML Command Job
az ml job create \
  -f src/data_prep/data_prep_job.yaml \
  --name $JOB_NAME \
  --set compute=$AZUREML_CPU_CLUSTER \
  --set outputs.ksh.path=azureml://datastores/workspaceblobstore/paths/${JOB_NAME}/totalseg-ksh

az ml job stream --name $JOB_NAME

az ml data create \
  --name totalseg-ksh \
  --type uri_folder \
  --description "Knee, shoulder, hip image+mask pairs" \
  --path azureml://datastores/workspaceblobstore/paths/${JOB_NAME}/totalseg-ksh