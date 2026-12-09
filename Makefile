export PYTHONPATH=$(PWD):$PYTHONPATH

download-data:
	@echo "Downloading training data from Total Segmentator"
	./scripts/download_data.sh

.PHONY: aks-bicep-whatif aks-bicep-deploy aks-acr-build aks-storage-upload \
	aks-storage-upload-data aks-storage-upload-model \
	aks-preprocess-submit aks-preprocess-wait aks-preprocess-logs aks-preprocess-cancel \
	aks-pytorchjob-submit aks-pytorchjob-status aks-pytorchjob-logs aks-pytorchjob-cancel \
	aks-render-preprocess-manifest aks-render-pytorchjob-manifest aks-artifact-download

aks-bicep-whatif:
	@./scripts/aks-bicep.sh what-if

aks-bicep-deploy:
	@./scripts/aks-bicep.sh deploy

aks-acr-build:
	@./scripts/aks-acr-build.sh

aks-storage-upload:
	@./scripts/aks-storage.sh upload

aks-storage-upload-data:
	@./scripts/aks-storage.sh upload-data

aks-storage-upload-model:
	@./scripts/aks-storage.sh upload-model

aks-artifact-download:
	@./scripts/aks-storage.sh download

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

aks-render-preprocess-manifest:
	@./scripts/aks-render-manifest.sh preprocess

aks-render-pytorchjob-manifest:
	@./scripts/aks-render-manifest.sh pytorchjob
