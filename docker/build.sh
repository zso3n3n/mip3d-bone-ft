#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

acr_name="${ACR_NAME:-}"
registry="${ACR_REGISTRY:-}"
tag="${IMAGE_TAG:-$(git -C "${REPO_ROOT}" rev-parse --short=12 HEAD)}"
target="all"
push=false
no_cache=false
platform="${PLATFORM:-linux/amd64}"
data_repository="${DATA_REPOSITORY:-mip3d-bone-data-prep}"
training_repository="${TRAINING_REPOSITORY:-mip3d-bone-training}"

usage() {
    cat <<'EOF'
Build the mip3d-bone-ft images from the repository root context.

Usage:
  docker/build.sh --acr NAME [options]
  docker/build.sh --registry HOST/ORGANIZATION [options]

Options:
  --acr NAME                 Azure Container Registry name (without .azurecr.io)
  --registry HOST            Full image registry prefix
  --tag TAG                  Image tag (default: current short Git commit)
  --target all|cpu|training  Image selection (default: all)
  --platform PLATFORM        Build platform (default: linux/amd64)
  --data-repository NAME     CPU image repository name
  --training-repository NAME
                              Training image repository name
  --push                     Push images after building
  --no-cache                 Disable the Docker build cache
  -h, --help                 Show this help

The script never logs in, reads credentials, or accesses .env files.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --acr)
            acr_name="${2:?--acr requires a value}"
            shift 2
            ;;
        --registry)
            registry="${2:?--registry requires a value}"
            shift 2
            ;;
        --tag)
            tag="${2:?--tag requires a value}"
            shift 2
            ;;
        --target)
            target="${2:?--target requires a value}"
            shift 2
            ;;
        --platform)
            platform="${2:?--platform requires a value}"
            shift 2
            ;;
        --data-repository)
            data_repository="${2:?--data-repository requires a value}"
            shift 2
            ;;
        --training-repository)
            training_repository="${2:?--training-repository requires a value}"
            shift 2
            ;;
        --push)
            push=true
            shift
            ;;
        --no-cache)
            no_cache=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -n "${registry}" ] && [ -n "${acr_name}" ]; then
    printf 'Specify either --acr or --registry, not both.\n' >&2
    exit 2
fi

if [ -n "${acr_name}" ]; then
    registry="${acr_name}.azurecr.io"
fi

if [ -z "${registry}" ]; then
    printf 'An ACR name or registry is required; use --acr or --registry.\n' >&2
    exit 2
fi

case "${target}" in
    all|cpu|training) ;;
    *)
        printf 'Invalid target: %s\n' "${target}" >&2
        exit 2
        ;;
esac

build_args=(buildx build --platform "${platform}" --provenance=true --sbom=true --tag)
cache_args=()
output_args=(--load)

if "${no_cache}"; then
    cache_args+=(--no-cache)
fi

if "${push}"; then
    output_args=(--push)
fi

build_image() {
    local dockerfile="$1"
    local image="$2"

    docker "${build_args[@]}" "${image}" \
        --file "${dockerfile}" \
        "${cache_args[@]}" \
        "${output_args[@]}" \
        "${REPO_ROOT}"
}

if [ "${target}" = "all" ] || [ "${target}" = "cpu" ]; then
    build_image \
        "${SCRIPT_DIR}/Dockerfile.data-prep" \
        "${registry}/${data_repository}:${tag}"
fi

if [ "${target}" = "all" ] || [ "${target}" = "training" ]; then
    build_image \
        "${SCRIPT_DIR}/Dockerfile.training" \
        "${registry}/${training_repository}:${tag}"
fi
