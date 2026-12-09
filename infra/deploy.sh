#!/usr/bin/env bash
set -euo pipefail

MODE="what-if"
PARAMETERS_FILE="infra/parameters/dev.bicepparam"
DEPLOYMENT_NAME="mip3d-bone-ft-$(date -u +%Y%m%d%H%M%S)"
LOCATION="southafricanorth"
SUBSCRIPTION_ID=""

usage() {
  cat <<'EOF'
Usage: infra/deploy.sh [options]

Options:
  --mode what-if|deploy   Run a what-if operation or deploy. Default: what-if
  --parameters FILE       Bicep parameters file. Default: infra/parameters/dev.bicepparam
  --name NAME             Subscription deployment name
  --subscription ID       Subscription ID or name to select before validation
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --parameters)
      PARAMETERS_FILE="${2:-}"
      shift 2
      ;;
    --name)
      DEPLOYMENT_NAME="${2:-}"
      shift 2
      ;;
    --subscription)
      SUBSCRIPTION_ID="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$MODE" != "what-if" && "$MODE" != "deploy" ]]; then
  echo "--mode must be what-if or deploy" >&2
  exit 2
fi

command -v az >/dev/null 2>&1 || {
  echo "Azure CLI (az) is required." >&2
  exit 1
}

[[ -f "infra/main.bicep" ]] || {
  echo "Run this script from the repository root." >&2
  exit 1
}

[[ -f "$PARAMETERS_FILE" ]] || {
  echo "Parameters file not found: $PARAMETERS_FILE" >&2
  exit 1
}

if [[ -n "$SUBSCRIPTION_ID" ]]; then
  az account set --subscription "$SUBSCRIPTION_ID"
fi

az bicep build --file infra/main.bicep --stdout >/dev/null
az bicep build-params --file "$PARAMETERS_FILE" --stdout >/dev/null

if [[ "$MODE" == "what-if" ]]; then
  az deployment sub what-if \
    --name "$DEPLOYMENT_NAME" \
    --location "$LOCATION" \
    --template-file infra/main.bicep \
    --parameters "$PARAMETERS_FILE"
else
  az deployment sub create \
    --name "$DEPLOYMENT_NAME" \
    --location "$LOCATION" \
    --template-file infra/main.bicep \
    --parameters "$PARAMETERS_FILE"
fi
