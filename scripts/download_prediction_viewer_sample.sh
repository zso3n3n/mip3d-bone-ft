#!/usr/bin/env bash
source .env
set -e

JOB_NAME="${1:-}"

# Set output directory
OUTPUT_DIR="data/pred_viewer/${JOB_NAME}"
mkdir -p "$OUTPUT_DIR"

# Download the 'output' directory from the Azure ML job using Azure CLI v2
echo "Downloading output files for job: $JOB_NAME to $OUTPUT_DIR"
az ml job download --name "$JOB_NAME" --download-path "$OUTPUT_DIR" --output-name "output_dir"