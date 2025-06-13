#!/usr/bin/env bash

set -e

### Create AzureML environment (if not exists)
# az ml environment create -f envs/data_prep_env.yaml

export REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
source "$REPO_ROOT"/.env

## Run AzureML Command Job
az ml job create -f jobs/data_prep_job.yaml
az ml job stream --follow

JOB=$(az ml job list --query "[?name=='prep_ksh'].name" -o tsv)

az ml data create \
  --name totalseg-ksh \
  --version 1 \
  --type uri_folder \
  --description "Knee, shoulder, hip image+mask pairs" \
  --path azureml://jobs/${JOB}/outputs/ksh