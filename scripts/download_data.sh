#!/usr/bin/env bash
# Run from the root of the repository

set -e

source .env

export SRC_URL="https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
export BLOB_NAME="raw/TotalSegmentator_v201.zip"

### download fine-tuning dataset to local
wget "$SRC_URL" -O data/TotalSegmentator_v201.zip # This is ~23 GB