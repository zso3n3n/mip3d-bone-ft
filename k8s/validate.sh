#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
targets=(
  "${script_dir}/base"
  "${script_dir}/infra"
  "${script_dir}/overlays/example"
  "${script_dir}/standalone/nccl-test"
)

if ! command -v kubectl >/dev/null 2>&1; then
  echo "ERROR: kubectl is required." >&2
  exit 1
fi

echo "Repository root: ${repo_root}"
for target in "${targets[@]}"; do
  relative="${target#"${repo_root}/"}"
  if kubectl kustomize "${target}" >/dev/null; then
    echo "Kustomize render: PASS  ${relative}"
  else
    echo "Kustomize render: FAIL  ${relative}" >&2
    exit 1
  fi
done

if command -v kubeconform >/dev/null 2>&1; then
  for target in "${targets[@]}"; do
    relative="${target#"${repo_root}/"}"
    kubectl kustomize "${target}" |
      kubeconform -strict -summary -ignore-missing-schemas
    echo "Kubeconform: PASS       ${relative}"
  done
else
  echo "Kubeconform: SKIP       kubeconform is not installed"
fi

if [[ "${VALIDATE_ON_CLUSTER:-0}" == "1" ]]; then
  echo "Client dry-run: RUN      current kubectl context"
  for target in "${targets[@]}"; do
    relative="${target#"${repo_root}/"}"
    kubectl apply --dry-run=client --validate=false -k "${target}" >/dev/null
    echo "Client dry-run: PASS    ${relative}"
  done
else
  echo "Client dry-run: SKIP     set VALIDATE_ON_CLUSTER=1 to use a reachable context"
fi

base_render="$(kubectl kustomize "${script_dir}/base")"

grep -q '^      replicas: 8$' <<<"${base_render}"
grep -q 'nominalQuota: "32"' <<<"${base_render}"
grep -q 'name: mip3d-workload' <<<"${base_render}"
! grep -q 'name: mlflow' <<<"${base_render}"
grep -q 'sizeLimit: 128Gi' <<<"${base_render}"
grep -q 'nvidia.com/gpu: "1"' <<<"${base_render}"
grep -q 'kueue.x-k8s.io/queue-name: mip3d-training' <<<"${base_render}"
grep -q 'name: mip3d-data-import' <<<"${base_render}"
grep -q 'name: allow-data-import-https' <<<"${base_render}"
grep -q 'ReadWriteMany' <<<"${base_render}"

rendered_node_pools="$(
  AKS_H100_VM_SIZE=Standard_ND96isr_H100_v5 \
  AKS_H100_MAX_CPUS=384 \
  AKS_H100_MAX_GPUS=32 \
    envsubst \
      '${AKS_H100_VM_SIZE} ${AKS_H100_MAX_CPUS} ${AKS_H100_MAX_GPUS}' \
      < "${repo_root}/k8s/infra/node-pools.yaml.template"
)"
grep -q 'cpu: "384"' <<<"${rendered_node_pools}"
grep -q 'nvidia.com/gpu: "32"' <<<"${rendered_node_pools}"
grep -q 'values: \["Standard_ND96isr_H100_v5"\]' <<<"${rendered_node_pools}"
grep -q 'name: mip3d-cpu' <<<"${rendered_node_pools}"
grep -q 'mip3d.io/compute-class: cpu' <<<"${rendered_node_pools}"
grep -q 'values: \["Standard_D8ds_v5"\]' <<<"${rendered_node_pools}"
echo "Manifest assertions: PASS"
