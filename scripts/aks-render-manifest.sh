#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=aks-common.sh
source "${SCRIPT_DIR}/aks-common.sh"
aks_load_env

kind="${1:-}"
[[ -n "${kind}" ]] ||
  aks_die "Usage: $0 {data-import|preprocess|pytorchjob} [output-path]"
if (( $# > 0 )); then
  shift
fi

job_name="${AKS_JOB_NAME:-$(aks_default_job_name "${kind}")}"
aks_validate_k8s_name AKS_JOB_NAME "${job_name}"

AKS_NAMESPACE="${AKS_NAMESPACE:-mip3d-bone-ft}"
AKS_MANIFEST_VERSION="${AKS_MANIFEST_VERSION:-v1}"
aks_require_value ACR_NAME "${ACR_NAME:-}"
aks_require_value AKS_IMAGE_REPOSITORY "${AKS_IMAGE_REPOSITORY:-}"
aks_require_value AKS_IMAGE_TAG "${AKS_IMAGE_TAG:-}"
AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT="${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT:-mip3d-workload}"
aks_validate_k8s_name AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT \
  "${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}"
aks_require_value AKS_WORKLOAD_IDENTITY_CLIENT_ID \
  "${AKS_WORKLOAD_IDENTITY_CLIENT_ID:-}"
aks_require_value TENANT_ID "${TENANT_ID:-}"
[[ "${AKS_MANIFEST_VERSION}" =~ ^v[0-9]+([.-][A-Za-z0-9]+)*$ ]] ||
  aks_die "AKS_MANIFEST_VERSION must look like v1, v2-rc1, or v1.2."

export AKS_JOB_NAME="${job_name}"
export AKS_CONTAINER_IMAGE="${AKS_CONTAINER_IMAGE:-${ACR_NAME}.azurecr.io/${AKS_IMAGE_REPOSITORY}:${AKS_IMAGE_TAG}}"
export AKS_MANIFEST_VERSION
export AKS_NAMESPACE
export AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT
export AKS_WORKLOAD_IDENTITY_CLIENT_ID
export TENANT_ID
export AKS_PREPROCESS_INPUT_PATH="${AKS_PREPROCESS_INPUT_PATH:-/data/raw/TotalSegmentator_v201.zip}"
export AKS_PREPROCESS_OUTPUT_PATH="${AKS_PREPROCESS_OUTPUT_PATH:-/data/prepared/totalseg-ksh}"
export AKS_DATA_IMPORT_SOURCE_URL="${AKS_DATA_IMPORT_SOURCE_URL:-https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip}"
export AKS_DATA_IMPORT_OUTPUT_PATH="${AKS_DATA_IMPORT_OUTPUT_PATH:-/data/raw/TotalSegmentator_v201.zip}"
export AKS_DATA_IMPORT_EXPECTED_SIZE="${AKS_DATA_IMPORT_EXPECTED_SIZE:-}"
export AKS_DATA_IMPORT_EXPECTED_SHA256="${AKS_DATA_IMPORT_EXPECTED_SHA256:-}"
export AKS_PYTORCH_DATA_PATH="${AKS_PYTORCH_DATA_PATH:-/data/prepared/totalseg-ksh}"
export AKS_PYTORCH_CHECKPOINT_PATH="${AKS_PYTORCH_CHECKPOINT_PATH:-/data/models/base/mip3d-base-checkpoint.safetensors}"
export AKS_PYTORCH_OUTPUT_PATH="${AKS_PYTORCH_OUTPUT_PATH:-/data/runs}"
export AKS_PYTORCH_WORKER_REPLICAS="${AKS_PYTORCH_WORKER_REPLICAS:-8}"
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
    $TENANT_ID $AKS_PREPROCESS_INPUT_PATH $AKS_PREPROCESS_OUTPUT_PATH
    $AKS_DATA_IMPORT_SOURCE_URL $AKS_DATA_IMPORT_OUTPUT_PATH
    $AKS_DATA_IMPORT_EXPECTED_SIZE $AKS_DATA_IMPORT_EXPECTED_SHA256
    $AKS_PYTORCH_DATA_PATH $AKS_PYTORCH_CHECKPOINT_PATH
    $AKS_PYTORCH_OUTPUT_PATH $AKS_PYTORCH_WORKER_REPLICAS
    $AKS_PYTORCH_GPU_COUNT $AKS_PYTORCH_MAX_EPOCHS' \
    < "${template}" > "${output}"
  aks_assert_no_placeholders "${output}"
  printf '%s\n' "${output}"
  exit 0
fi

case "${kind}" in
  data-import)
    [[ "${AKS_DATA_IMPORT_SOURCE_URL}" =~ ^https://[^[:space:]]+$ ]] ||
      aks_die "AKS_DATA_IMPORT_SOURCE_URL must be an HTTPS URL."
    source_url_escaped="$(aks_yaml_quote "${AKS_DATA_IMPORT_SOURCE_URL}")"
    output_path_escaped="$(aks_yaml_quote "${AKS_DATA_IMPORT_OUTPUT_PATH}")"
    optional_size_argument=""
    optional_checksum_argument=""
    if [[ -n "${AKS_DATA_IMPORT_EXPECTED_SIZE}" ]]; then
      aks_require_integer AKS_DATA_IMPORT_EXPECTED_SIZE \
        "${AKS_DATA_IMPORT_EXPECTED_SIZE}"
      optional_size_argument=$(cat <<EOF
            - --expected-size
            - "${AKS_DATA_IMPORT_EXPECTED_SIZE}"
EOF
)
    fi
    if [[ -n "${AKS_DATA_IMPORT_EXPECTED_SHA256}" ]]; then
      [[ "${AKS_DATA_IMPORT_EXPECTED_SHA256}" =~ ^[[:xdigit:]]{64}$ ]] ||
        aks_die "AKS_DATA_IMPORT_EXPECTED_SHA256 must contain 64 hexadecimal characters."
      optional_checksum_argument=$(cat <<EOF
            - --expected-sha256
            - "${AKS_DATA_IMPORT_EXPECTED_SHA256}"
EOF
)
    fi
    cat > "${output}" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${job_name}
  namespace: ${AKS_NAMESPACE}
  labels:
    app.kubernetes.io/name: mip3d-data-import
    app.kubernetes.io/version: "${AKS_MANIFEST_VERSION}"
    kueue.x-k8s.io/queue-name: mip3d-preprocess
spec:
  suspend: true
  activeDeadlineSeconds: ${AKS_DATA_IMPORT_DEADLINE_SECONDS:-43200}
  backoffLimit: ${AKS_JOB_BACKOFF_LIMIT:-5}
  ttlSecondsAfterFinished: ${AKS_JOB_TTL_SECONDS:-86400}
  template:
    metadata:
      labels:
        app.kubernetes.io/name: mip3d-data-import
        azure.workload.identity/use: "true"
    spec:
      serviceAccountName: ${AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT}
      priorityClassName: mip3d-preprocess
      restartPolicy: Never
      automountServiceAccountToken: false
      nodeSelector:
        mip3d.io/compute-class: cpu
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        runAsGroup: 10001
        fsGroup: 10001
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: data-import
          image: ${AKS_CONTAINER_IMAGE}
          imagePullPolicy: IfNotPresent
          command:
            - python
            - /app/import_dataset.py
          args:
            - --url
            - "${source_url_escaped}"
            - --output
            - "${output_path_escaped}"
${optional_size_argument}
${optional_checksum_argument}
          resources:
            requests:
              cpu: "1"
              memory: 2Gi
              ephemeral-storage: 2Gi
            limits:
              cpu: "2"
              memory: 4Gi
              ephemeral-storage: 8Gi
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop:
                - ALL
          volumeMounts:
            - name: blob-raw
              mountPath: /data/raw
            - name: tmp
              mountPath: /tmp
      volumes:
        - name: blob-raw
          persistentVolumeClaim:
            claimName: mip3d-blob-raw-import
        - name: tmp
          emptyDir:
            sizeLimit: 1Gi
EOF
    ;;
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
    kueue.x-k8s.io/queue-name: mip3d-preprocess
spec:
  suspend: true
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
              value: "${TENANT_ID}"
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
    [[ "${AKS_PYTORCH_GPU_COUNT}" == "1" ]] ||
      aks_die "AKS_PYTORCH_GPU_COUNT must be 1 for the one-GPU-per-worker H100 job."
    (( AKS_PYTORCH_WORKER_REPLICAS <= 32 )) ||
      aks_die "AKS_PYTORCH_WORKER_REPLICAS must not exceed 32 GPUs on four H100 nodes."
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
    kueue.x-k8s.io/queue-name: mip3d-training
spec:
  runPolicy:
    suspend: true
  pytorchReplicaSpecs:
    Worker:
      replicas: ${AKS_PYTORCH_WORKER_REPLICAS:-8}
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
                  value: "${TENANT_ID}"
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
    aks_die "Unknown manifest kind: ${kind}. Use data-import, preprocess, or pytorchjob."
    ;;
esac

aks_assert_no_placeholders "${output}"
printf '%s\n' "${output}"
