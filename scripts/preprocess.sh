#!/usr/bin/env bash

set -e

source .env
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

export JOB_NAME=ksh-parallel-job-$(date +"%Y%m%d%H%M%S")

## Run AzureML Command Job
az ml job create \
  -f src/data_prep/data_prep_job.yaml \
  --name $JOB_NAME \
  --set compute=$AZUREML_CPU_CLUSTER \
  --set outputs.ksh.path=azureml://datastores/${AZUREML_DATASTORE}/paths/${JOB_NAME}/totalseg-ksh

# Wait for job to complete
echo "Waiting for job to complete..."
az ml job show --name $JOB_NAME --query status -o tsv | while read status; do
  if [[ "$status" == "Completed" ]]; then
    echo "Job completed successfully"
    break
  elif [[ "$status" == "Failed" || "$status" == "Canceled" ]]; then
    echo "Job failed or was canceled"
    exit 1
  fi
  sleep 30
  az ml job show --name $JOB_NAME --query status -o tsv
done

# Register new dataset as AzureML Data Asset
az ml data create \
  --name totalseg-ksh \
  --type uri_folder \
  --description "Knee, shoulder, hip image+mask pairs" \
  --path azureml://datastores/${AZUREML_DATASTORE}/paths/${JOB_NAME}/totalseg-ksh