export PYTHONPATH=$(PWD):$PYTHONPATH

download-data:
	@echo "Downloading training data from Total Segmentator"
	./scripts/download_data.sh

upload-data:
	@echo "Uploading training data as an AzureML data asset..."
	./scripts/upload_data_to_aml.sh

download-model:
	@echo "Downloading pre-trained model from Azure"
	./scripts/download_model.sh

upload-model:
	@echo "Uploading fine-tuned model to AzureML as a data asset..."
	./scripts/upload_model_to_aml.sh

preprocess:
	@echo "Preprocessing data..."
	./scripts/preprocess.sh

finetune:
	@echo "Fine-tuning the model..."
	./scripts/finetune.sh

data-env:
	@echo "Creating Data Environment in AzureML..."
	./scripts/create_data_env.sh

finetune-env:
	@echo "Creating Finetune Environment in AzureML..."
	./scripts/create_finetune_env.sh