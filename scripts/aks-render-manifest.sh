#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

kind="${1:-}"
[[ -n "${kind}" ]] || aks_die "Usage: $0 {preprocess|pytorchjob} [output-path]"
if (( $# > 0 )); then
  shift
fi

job_name="${AKS_JOB_NAME:-$(aks_default_job_name "${kind}")}"
aks_validate_k8s_name AKS_JOB_NAME "${job_name}"

aks_require_value AKS_NAMESPACE "${AKS_NAMESPACE:-}"
aks_require_value AKS_MANIFEST_VERSION "${AKS_MANIFEST_VERSION:-}"
aks_require_value AKS_ACR_NAME "${AKS_ACR_NAME:-}"
aks_require_value AKS_IMAGE_REPOSITORY "${AKS_IMAGE_REPOSITORY:-}"
aks_require_value AKS_IMAGE_TAG "${AKS_IMAGE_TAG:-}"
aks_require_value AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT \
  "${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT:-}"
aks_require_value AKS_WORKLOAD_IDENTITY_CLIENT_ID \
  "${AKS_WORKLOAD_IDENTITY_CLIENT_ID:-}"
aks_require_value AKS_TENANT_ID "${AKS_TENANT_ID:-}"
[[ "${AKS_MANIFEST_VERSION}" =~ ^v[0-9]+([.-][A-Za-z0-9]+)*$ ]] ||
  aks_die "AKS_MANIFEST_VERSION must look like v1, v2-rc1, or v1.2."

export AKS_JOB_NAME="${job_name}"
export AKS_CONTAINER_IMAGE="${AKS_CONTAINER_IMAGE:-${AKS_ACR_NAME}.azurecr.io/${AKS_IMAGE_REPOSITORY}:${AKS_IMAGE_TAG}}"
export AKS_MANIFEST_VERSION
export AKS_NAMESPACE
export AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT
export AKS_WORKLOAD_IDENTITY_CLIENT_ID
export AKS_TENANT_ID
export AKS_PREPROCESS_INPUT_PATH="${AKS_PREPROCESS_INPUT_PATH:-}"
export AKS_PREPROCESS_OUTPUT_PATH="${AKS_PREPROCESS_OUTPUT_PATH:-}"
export AKS_PYTORCH_DATA_PATH="${AKS_PYTORCH_DATA_PATH:-}"
export AKS_PYTORCH_CHECKPOINT_PATH="${AKS_PYTORCH_CHECKPOINT_PATH:-}"
export AKS_PYTORCH_OUTPUT_PATH="${AKS_PYTORCH_OUTPUT_PATH:-}"
export AKS_PYTORCH_WORKER_REPLICAS="${AKS_PYTORCH_WORKER_REPLICAS:-7}"
export AKS_PYTORCH_GPU_COUNT="${AKS_PYTORCH_GPU_COUNT:-1}"
export AKS_PYTORCH_MAX_EPOCHS="${AKS_PYTORCH_MAX_EPOCHS:-1}"

manifest_dir="${AKS_MANIFEST_DIR:-${AKS_ROOT_DIR}/artifacts/aks/manifests}/${AKS_MANIFEST_VERSION}"
output="${1:-${AKS_JOB_MANIFEST:-${manifest_dir}/${job_name}.yaml}}"
mkdir -p "$(dirname "${output}")"

template="${AKS_JOB_MANIFEST_TEMPLATE:-}"
if [[ -z "${template}" && "${kind}" == "preprocess" ]]; then
  template="${AKS_PREPROCESS_MANIFEST_TEMPLATE:-}"
elif [[ -z "${template}" && "${kind}" == "pytorchjob" ]]; then
  template="${AKS_PYTORCH_JOB_MANIFEST_TEMPLATE:-}"
fi
if [[ -n "${template}" ]]; then
  aks_require_file AKS_JOB_MANIFEST_TEMPLATE "${template}"
  aks_require_command envsubst
  envsubst \
    '$AKS_JOB_NAME $AKS_NAMESPACE $AKS_MANIFEST_VERSION $AKS_CONTAINER_IMAGE
    $AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT $AKS_WORKLOAD_IDENTITY_CLIENT_ID
    $AKS_TENANT_ID $AKS_PREPROCESS_INPUT_PATH $AKS_PREPROCESS_OUTPUT_PATH
    $AKS_PYTORCH_DATA_PATH $AKS_PYTORCH_CHECKPOINT_PATH
    $AKS_PYTORCH_OUTPUT_PATH $AKS_PYTORCH_WORKER_REPLICAS
    $AKS_PYTORCH_GPU_COUNT $AKS_PYTORCH_MAX_EPOCHS' \
    < "${template}" > "${output}"
  aks_assert_no_placeholders "${output}"
  printf '%s\n' "${output}"
  exit 0
fi

case "${kind}" in
  preprocess)
    aks_require_value AKS_PREPROCESS_INPUT_PATH "${AKS_PREPROCESS_INPUT_PATH:-}"
    aks_require_value AKS_PREPROCESS_OUTPUT_PATH "${AKS_PREPROCESS_OUTPUT_PATH:-}"
    command="${AKS_PREPROCESS_COMMAND:-python parallel_extract_ksh.py --zip \"\$AKS_PREPROCESS_INPUT_PATH\" --out_dir \"\$AKS_PREPROCESS_OUTPUT_PATH\"}"
    command_escaped="$(aks_yaml_quote "${command}")"
    input_path_escaped="$(aks_yaml_quote "${AKS_PREPROCESS_INPUT_PATH}")"
    output_path_escaped="$(aks_yaml_quote "${AKS_PREPROCESS_OUTPUT_PATH}")"
    cat > "${output}" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${job_name}
  namespace: ${AKS_NAMESPACE}
  labels:
    app.kubernetes.io/name: mip3d-bone-preprocess
    app.kubernetes.io/version: "${AKS_MANIFEST_VERSION}"
spec:
  backoffLimit: ${AKS_JOB_BACKOFF_LIMIT:-2}
  ttlSecondsAfterFinished: ${AKS_JOB_TTL_SECONDS:-86400}
  template:
    metadata:
      labels:
        azure.workload.identity/use: "true"
        app.kubernetes.io/name: mip3d-bone-preprocess
    spec:
      serviceAccountName: ${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}
      priorityClassName: mip3d-preprocess
      restartPolicy: Never
      nodeSelector:
        mip3d.io/compute-class: cpu
      securityContext:
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: preprocess
          image: ${AKS_CONTAINER_IMAGE}
          imagePullPolicy: IfNotPresent
          command:
            - /bin/sh
            - -ec
          args:
            - "${command_escaped}"
          env:
            - name: AZURE_CLIENT_ID
              value: "${AKS_WORKLOAD_IDENTITY_CLIENT_ID}"
            - name: AZURE_TENANT_ID
              value: "${AKS_TENANT_ID}"
            - name: AKS_PREPROCESS_INPUT_PATH
              value: "${input_path_escaped}"
            - name: AKS_PREPROCESS_OUTPUT_PATH
              value: "${output_path_escaped}"
          volumeMounts:
            - name: blob-raw
              mountPath: /data/raw
              readOnly: true
            - name: blob-prepared
              mountPath: /data/prepared
      volumes:
        - name: blob-raw
          persistentVolumeClaim:
            claimName: mip3d-blob-raw
            readOnly: true
        - name: blob-prepared
          persistentVolumeClaim:
            claimName: mip3d-blob-prepared
EOF
    ;;
  pytorchjob)
    aks_require_value AKS_PYTORCH_DATA_PATH "${AKS_PYTORCH_DATA_PATH:-}"
    aks_require_value AKS_PYTORCH_CHECKPOINT_PATH \
      "${AKS_PYTORCH_CHECKPOINT_PATH:-}"
    aks_require_value AKS_PYTORCH_OUTPUT_PATH "${AKS_PYTORCH_OUTPUT_PATH:-}"
    aks_require_integer AKS_PYTORCH_WORKER_REPLICAS \
      "${AKS_PYTORCH_WORKER_REPLICAS:-1}"
    aks_require_integer AKS_PYTORCH_GPU_COUNT "${AKS_PYTORCH_GPU_COUNT:-1}"
    command="${AKS_TRAIN_COMMAND:-python /app/train.py --config /app/config.yaml --data_path \"\$AKS_PYTORCH_DATA_PATH\" --checkpoint \"\$AKS_PYTORCH_CHECKPOINT_PATH\" --output_dir \"\$AKS_PYTORCH_OUTPUT_PATH/\$RUN_ID\" --max_epochs \"\$AKS_PYTORCH_MAX_EPOCHS\"}"
    command_escaped="$(aks_yaml_quote "${command}")"
    data_path_escaped="$(aks_yaml_quote "${AKS_PYTORCH_DATA_PATH}")"
    checkpoint_path_escaped="$(aks_yaml_quote "${AKS_PYTORCH_CHECKPOINT_PATH}")"
    output_path_escaped="$(aks_yaml_quote "${AKS_PYTORCH_OUTPUT_PATH}")"
    cat > "${output}" <<EOF
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: ${job_name}
  namespace: ${AKS_NAMESPACE}
  labels:
    app.kubernetes.io/name: mip3d-bone-finetune
    app.kubernetes.io/version: "${AKS_MANIFEST_VERSION}"
spec:
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      restartPolicy: OnFailure
      template:
        metadata:
          labels:
            azure.workload.identity/use: "true"
            training-job: ${job_name}
        spec:
          serviceAccountName: ${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}
          priorityClassName: mip3d-training-high
          restartPolicy: OnFailure
          nodeSelector:
            mip3d.io/gpu-placement: h100-training
          tolerations:
            - key: workload.azure.com/accelerator
              operator: Equal
              value: h100
              effect: NoSchedule
          containers:
            - name: pytorch
              image: ${AKS_CONTAINER_IMAGE}
              imagePullPolicy: IfNotPresent
              command:
                - /bin/sh
                - -ec
              args:
                - "${command_escaped}"
              env:
                - name: AZURE_CLIENT_ID
                  value: "${AKS_WORKLOAD_IDENTITY_CLIENT_ID}"
                - name: AZURE_TENANT_ID
                  value: "${AKS_TENANT_ID}"
                - name: RUN_ID
                  value: "${job_name}"
                - name: AKS_PYTORCH_MAX_EPOCHS
                  value: "${AKS_PYTORCH_MAX_EPOCHS}"
                - name: AKS_PYTORCH_DATA_PATH
                  value: "${data_path_escaped}"
                - name: AKS_PYTORCH_CHECKPOINT_PATH
                  value: "${checkpoint_path_escaped}"
                - name: AKS_PYTORCH_OUTPUT_PATH
                  value: "${output_path_escaped}"
              resources:
                requests:
                  cpu: "8"
                  memory: 128Gi
                  nvidia.com/gpu: "${AKS_PYTORCH_GPU_COUNT:-1}"
                limits:
                  cpu: "12"
                  memory: 160Gi
                  nvidia.com/gpu: "${AKS_PYTORCH_GPU_COUNT:-1}"
              volumeMounts:
                - name: dshm
                  mountPath: /dev/shm
                - name: blob-prepared
                  mountPath: /data/prepared
                  readOnly: true
                - name: blob-models
                  mountPath: /data/models
                  readOnly: true
                - name: blob-runs
                  mountPath: /data/runs
          volumes:
            - name: dshm
              emptyDir:
                medium: Memory
                sizeLimit: 128Gi
            - name: blob-prepared
              persistentVolumeClaim:
                claimName: mip3d-blob-prepared
                readOnly: true
            - name: blob-models
              persistentVolumeClaim:
                claimName: mip3d-blob-models
                readOnly: true
            - name: blob-runs
              persistentVolumeClaim:
                claimName: mip3d-blob-runs
    Worker:
      replicas: ${AKS_PYTORCH_WORKER_REPLICAS:-7}
      restartPolicy: OnFailure
      template:
        metadata:
          labels:
            azure.workload.identity/use: "true"
            training-job: ${job_name}
        spec:
          serviceAccountName: ${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}
          priorityClassName: mip3d-training-high
          restartPolicy: OnFailure
          nodeSelector:
            mip3d.io/gpu-placement: h100-training
          tolerations:
            - key: workload.azure.com/accelerator
              operator: Equal
              value: h100
              effect: NoSchedule
          topologySpreadConstraints:
            - maxSkew: 1
              topologyKey: kubernetes.io/hostname
              whenUnsatisfiable: DoNotSchedule
              labelSelector:
                matchLabels:
                  training-job: ${job_name}
          containers:
            - name: pytorch
              image: ${AKS_CONTAINER_IMAGE}
              imagePullPolicy: IfNotPresent
              command:
                - /bin/sh
                - -ec
              args:
                - "${command_escaped}"
              env:
                - name: AZURE_CLIENT_ID
                  value: "${AKS_WORKLOAD_IDENTITY_CLIENT_ID}"
                - name: AZURE_TENANT_ID
                  value: "${AKS_TENANT_ID}"
                - name: RUN_ID
                  value: "${job_name}"
                - name: AKS_PYTORCH_MAX_EPOCHS
                  value: "${AKS_PYTORCH_MAX_EPOCHS}"
                - name: AKS_PYTORCH_DATA_PATH
                  value: "${data_path_escaped}"
                - name: AKS_PYTORCH_CHECKPOINT_PATH
                  value: "${checkpoint_path_escaped}"
                - name: AKS_PYTORCH_OUTPUT_PATH
                  value: "${output_path_escaped}"
              resources:
                requests:
                  cpu: "8"
                  memory: 128Gi
                  nvidia.com/gpu: "${AKS_PYTORCH_GPU_COUNT:-1}"
                limits:
                  cpu: "12"
                  memory: 160Gi
                  nvidia.com/gpu: "${AKS_PYTORCH_GPU_COUNT:-1}"
              volumeMounts:
                - name: dshm
                  mountPath: /dev/shm
                - name: blob-prepared
                  mountPath: /data/prepared
                  readOnly: true
                - name: blob-models
                  mountPath: /data/models
                  readOnly: true
                - name: blob-runs
                  mountPath: /data/runs
          volumes:
            - name: dshm
              emptyDir:
                medium: Memory
                sizeLimit: 128Gi
            - name: blob-prepared
              persistentVolumeClaim:
                claimName: mip3d-blob-prepared
                readOnly: true
            - name: blob-models
              persistentVolumeClaim:
                claimName: mip3d-blob-models
                readOnly: true
            - name: blob-runs
              persistentVolumeClaim:
                claimName: mip3d-blob-runs
EOF
    ;;
  *)
    aks_die "Unknown manifest kind: ${kind}. Use preprocess or pytorchjob."
    ;;
esac

aks_assert_no_placeholders "${output}"
printf '%s\n' "${output}"
