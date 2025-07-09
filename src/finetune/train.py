"""
Main training script for MedImageParse3D bone segmentation fine-tuning.
"""

import os
import sys
import argparse
import yaml
import torch
import torch.distributed as dist
import logging
from pathlib import Path
from typing import Dict, Optional

# Add MedImageParse3d to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'MedImageParse3d'))

from dataset import create_dataloaders
from model import MedImageParse3DFinetune
from trainer import FinetuneTrainer
from losses import SegmentationLoss
from metrics import SegmentationMetrics


def setup_distributed() -> tuple[int, int, int]:
    """Setup distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        # Initialize distributed training
        dist.init_process_group(
            backend='nccl',
            init_method='env://'
        )
        
        # Get world_size from torch distributed after initialization
        world_size = dist.get_world_size()
        
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, rank
    else:
        # Single GPU training
        return 0, 1, 0


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def create_model(config: Dict, checkpoint_path: Optional[str] = None) -> MedImageParse3DFinetune:
    """Create and initialize the model."""
    try:
        # Correct imports based on the actual module structure
        from MedImageParse3d.modeling.seem import SEEMModel, MaskFormerHead
        from MedImageParse3d.modeling.backbone.focal import D2FocalNet
        from hydra import compose, initialize
        
        # Initialize Hydra configuration with the new API
        with initialize(version_base=None, config_path="MedImageParse3d/configs"):
            # Create model configuration
            cfg = compose(config_name="seem_model")
            
            # Create backbone
            backbone = D2FocalNet(**config['model']['backbone'])
            
            # Create pixel decoder and predictor using Hydra configs
            from hydra.utils import instantiate
            pixel_decoder = instantiate(cfg.sem_seg_head.pixel_decoder)
            predictor = instantiate(cfg.sem_seg_head.predictor)
            
            # Create MaskFormerHead with proper components
            sem_seg_head = MaskFormerHead(
                pixel_decoder=pixel_decoder,
                predictor=predictor
            )
            
            # Create base model
            base_model = SEEMModel(
                backbone=backbone,
                sem_seg_head=sem_seg_head,
                convolute_outputs=config['model']['convolute_outputs'],
                out_channels_1=config['model']['out_channels_1']
            )
            
            # Create fine-tuned model
            model = MedImageParse3DFinetune(
                base_model=base_model,
                num_bone_classes=config['model']['num_bone_classes'],
                freeze_components=config['model']['freeze_components']
            )
            
            # Load pretrained weights if provided
            if checkpoint_path:
                model.load_pretrained_weights(checkpoint_path)
            
            return model
            
    except Exception as e:
        # Log the error and exit gracefully
        logging.error(f"Failed to create model: {e}")
        logging.error(f"Error type: {type(e).__name__}")
        logging.error(f"Checkpoint path: {checkpoint_path}")
        logging.error("Model creation failed. Exiting...")
        
        # Re-raise the exception to be handled by the caller
        raise RuntimeError(f"Model creation failed: {e}") from e


def main():
    """Main training function with MLflow integration."""
    parser = argparse.ArgumentParser(description="MedImageParse3D Bone Segmentation Fine-tuning")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--run_name', type=str, help='Run name for MLflow tracking')
    parser.add_argument('--resume', type=str, help='Path to resume training from')
    
    args = parser.parse_args()
    
    # Setup distributed training
    local_rank, world_size, global_rank = setup_distributed()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output subdirectories
    output_dir = Path(args.output_dir)
    model_dir = output_dir / "model"
    logs_dir = output_dir / "logs"
    evaluation_dir = output_dir / "evaluation"
    
    # Create directories if they don't exist (only on main process)
    if local_rank == 0:
        model_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        evaluation_dir.mkdir(parents=True, exist_ok=True)
    
    # Override config with CLI arguments and directory paths
    config['dataset']['data_path'] = args.data_path
    config['training']['checkpoint_dir'] = str(model_dir)
    config['training']['logs_dir'] = str(logs_dir)
    config['training']['evaluation_dir'] = str(evaluation_dir)
    
    # Set up experiment and run names for MLflow
    config['experiment_name'] = 'mip3d-bone-finetune'
    
    # Use job name for run name
    config['run_name'] = os.environ.get('AZUREML_JOB_NAME', 'local-training')
    
    if local_rank == 0:
        print(f"Starting MLflow-enabled training job: {config['run_name']}")
        print(f"World size: {world_size}, Local rank: {local_rank}")
        print(f"Config experiment: {config['experiment_name']}")
        print(f"Output directories:")
        print(f"  - Model: {model_dir}")
        print(f"  - Logs: {logs_dir}")
        print(f"  - Evaluation: {evaluation_dir}")
    
    # Setup logging with file output
    log_file = logs_dir / f"training_rank_{local_rank}.log" if local_rank == 0 else None
    logging.basicConfig(
        level=logging.INFO if local_rank == 0 else logging.WARNING,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )
    
    # Create model
    try:
        model = create_model(config, args.checkpoint)
        if local_rank == 0:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Created model with {trainable_params:,} trainable parameters")
    except Exception as e:
        if local_rank == 0:
            print(f"Error creating model: {e}")
        raise
    
    # Create dataloaders
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            data_path=config['dataset']['data_path'],
            config=config,
            world_size=world_size,
            rank=global_rank
        )
        if local_rank == 0:
            print(f"Created dataloaders: Train={len(train_loader)}, Val={len(val_loader)}")
    except Exception as e:
        if local_rank == 0:
            print(f"Error creating dataloaders: {e}")
        raise
    
    # Create trainer with MLflow integration
    try:
        trainer = FinetuneTrainer(
            model=model,
            train_dataset=train_loader.dataset,
            val_dataset=val_loader.dataset,
            config=config,
            local_rank=local_rank,
            world_size=world_size
        )
        if local_rank == 0:
            print("Created trainer with MLflow integration")
    except Exception as e:
        if local_rank == 0:
            print(f"Error creating trainer: {e}")
        raise
    
    # Resume training if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        if local_rank == 0:
            print(f"Resumed training from {args.resume}")
    
    # Start training
    try:
        if local_rank == 0:
            print("Starting training...")
        trainer.train()
        if local_rank == 0:
            print("Training completed successfully!")
            print("Check AzureML Studio for MLflow experiment tracking and visualizations")
    except Exception as e:
        if local_rank == 0:
            print(f"Training failed: {e}")
        raise
    finally:
        # Cleanup distributed training
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
