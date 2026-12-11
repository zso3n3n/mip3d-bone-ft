export PYTHONPATH=$(PWD):$PYTHONPATH

.PHONY: aks-infra-preflight aks-infra-deploy \
	aks-infra-destroy aks-infra-destroy-confirm aks-operators-install \
	aks-k8s-validate aks-acr-build aks-storage-upload-model \
	aks-data-import-submit aks-data-import-wait aks-data-import-logs \
	aks-data-import-cancel aks-rbac-reader-grant aks-rbac-reader-check \
	aks-rbac-reader-revoke aks-preprocess-submit aks-preprocess-wait \
	aks-preprocess-logs aks-preprocess-cancel aks-pytorchjob-submit \
	aks-pytorchjob-status aks-pytorchjob-logs aks-pytorchjob-cancel \
	aks-render-data-import-manifest aks-render-preprocess-manifest \
	aks-render-pytorchjob-manifest

aks-infra-preflight:
	@./infra/deploy.sh preflight

aks-infra-deploy:
	@./infra/deploy.sh provision

aks-infra-destroy:
	@./infra/destroy.sh

aks-infra-destroy-confirm:
	@./infra/destroy.sh --yes

aks-operators-install:
	@./scripts/aks-operators.sh install

aks-k8s-validate:
	@./k8s/validate.sh

aks-acr-build:
	@./scripts/aks-acr-build.sh

aks-storage-upload-model:
	@./scripts/aks-storage.sh upload-model

aks-data-import-submit:
	@./scripts/aks-data-import.sh submit $(AKS_DATA_IMPORT_JOB_NAME)

aks-data-import-wait:
	@./scripts/aks-data-import.sh wait $(AKS_DATA_IMPORT_JOB_NAME)

aks-data-import-logs:
	@./scripts/aks-data-import.sh logs $(AKS_DATA_IMPORT_JOB_NAME)

aks-data-import-cancel:
	@./scripts/aks-data-import.sh cancel $(AKS_DATA_IMPORT_JOB_NAME)

aks-rbac-reader-grant:
	@./scripts/aks-rbac.sh grant-reader $(AKS_RBAC_ASSIGNEE)

aks-rbac-reader-check:
	@./scripts/aks-rbac.sh check $(AKS_RBAC_ASSIGNEE)

aks-rbac-reader-revoke:
	@./scripts/aks-rbac.sh revoke-reader $(AKS_RBAC_ASSIGNEE)

aks-preprocess-submit:
	@./scripts/aks-preprocess.sh submit $(AKS_JOB_NAME)

aks-preprocess-wait:
	@./scripts/aks-preprocess.sh wait $(AKS_JOB_NAME)

aks-preprocess-logs:
	@./scripts/aks-preprocess.sh logs $(AKS_JOB_NAME)

aks-preprocess-cancel:
	@./scripts/aks-preprocess.sh cancel $(AKS_JOB_NAME)

aks-pytorchjob-submit:
	@./scripts/aks-pytorchjob.sh submit $(AKS_PYTORCH_JOB_NAME)

aks-pytorchjob-status:
	@./scripts/aks-pytorchjob.sh status $(AKS_PYTORCH_JOB_NAME)

aks-pytorchjob-logs:
	@./scripts/aks-pytorchjob.sh logs $(AKS_PYTORCH_JOB_NAME)

aks-pytorchjob-cancel:
	@./scripts/aks-pytorchjob.sh cancel $(AKS_PYTORCH_JOB_NAME)

aks-render-data-import-manifest:
	@./scripts/aks-render-manifest.sh data-import

aks-render-preprocess-manifest:
	@./scripts/aks-render-manifest.sh preprocess

aks-render-pytorchjob-manifest:
	@./scripts/aks-render-manifest.sh pytorchjob
