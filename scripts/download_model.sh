#!/usr/bin/env bash

set -e

source .env
az configure --defaults group=$RESOURCE_GROUP workspace=$WORKSPACE_NAME

mkdir model

# Download the MedImageParse3D model version 2 from Azure ML registry
az ml model download \
  --name MedImageParse3D \
  --version 2 \
  --registry-name azureml \
  --download-path ./model
