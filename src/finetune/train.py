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
import mlflow
from pathlib import Path
from typing import Dict


# Add MedImageParse3d to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'MedImageParse3d'))

from dataset import create_dataloaders
from model import create_ft_model
from trainer import Trainer


def initialize_distributed_backend() -> tuple[int, int, int]:
    """Initialize distributed backend and return rank information."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        # Initialize distributed training backend
        dist.init_process_group(
            backend='nccl',
            init_method='env://'
        )
        
        # Get world_size from torch distributed after initialization
        world_size = dist.get_world_size()
        
        # Set CUDA device for this process (only backend setup, no model movement)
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

def setup_device(local_rank: int) -> torch.device:
    """Setup device according to availability (device is already set by distributed backend)."""
    print("CUDA available: ", torch.cuda.is_available(), "Devices available: ", torch.cuda.device_count())
    
    if torch.cuda.is_available():
        device = torch.device(type="cuda", index=local_rank)
        # Note: torch.cuda.set_device() already called by initialize_distributed_backend()
    else:
        device = torch.device("cpu")
    
    print("Device: ", device)
    return device

def validate_config(config: Dict) -> None:
    """Validate configuration to catch issues early."""
    required_keys = [
        'model.num_bone_classes',
        'model.freeze_components',
        'dataset.data_path',
        'training.batch_size',
        'training.max_epochs'
    ]
    
    for key in required_keys:
        keys = key.split('.')
        current = config
        try:
            for k in keys:
                current = current[k]
        except KeyError:
            raise ValueError(f"Missing required configuration key: {key}")
    
    # Validate specific values
    if config['model']['num_bone_classes'] <= 0:
        raise ValueError("num_bone_classes must be positive")
    
    if not os.path.exists(config['dataset']['data_path']):
        raise ValueError(f"Data path does not exist: {config['dataset']['data_path']}")
    
def _flatten(d, parent=''):
    out = {}
    for k, v in d.items():
        key = f"{parent}.{k}" if parent else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out

def create_model(config: Dict, checkpoint_path: str):
    """Create and initialize the refactored fine-tuned model."""
    try:
        logging.info("Creating refactored fine-tuned model architecture...")
        
        # Create the new fine-tuned model
        model = create_ft_model(config, checkpoint_path)
        
        logging.info("✅ Fine-tuned model created successfully")
        return model
        
    except Exception as e:
        logging.error(f"Failed to create model: {e}")
        logging.error(f"Error type: {type(e).__name__}")
        logging.error("Model creation failed. Exiting...")
        
        # Re-raise the exception to be handled by the caller
        raise RuntimeError(f"Model creation failed: {e}") from e


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="MedImageParse3D Bone Segmentation Fine-tuning")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    
    args = parser.parse_args()
    
    # Load and validate configuration
    config = load_config(args.config)
    config['dataset']['data_path'] = args.data_path
    validate_config(config)
    
    # Make scheduler t-max equal max epochs
    config['training']['scheduler']['T_max'] = config['training']['max_epochs']

    # Setup distributed backend
    local_rank, world_size, global_rank = initialize_distributed_backend()

    # Setup logging for AzureML with better visibility
    # Configure root logger to ensure all logs are captured
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    
    # Remove existing handlers to avoid conflicts
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create console handler with formatting
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Ensure all relevant loggers use this configuration
    logging.getLogger('__main__').setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    logging.getLogger('train').setLevel(logging.INFO if local_rank == 0 else logging.WARNING)
    
    # Force flush for AzureML
    sys.stdout.flush()
    sys.stderr.flush()

    # Log config params with MLFlow
    for section in ["training","model", "loss"]:
        if section in config:
            for k, v in _flatten(config.get(section, {}), parent=section).items():
                # Truncate long values to fit MLflow's 250 char limit
                if isinstance(v, (list, dict)):
                    v = str(v)[:247] + "..." if len(str(v)) > 250 else str(v)
                elif isinstance(v, str) and len(v) > 250:
                    v = v[:247] + "..."
                mlflow.log_param(k, v)
    
    try:
          
        # Setup device (backend already initialized, just get device reference)
        device = setup_device(local_rank)
        
        # Create output subdirectories
        output_dir = Path(args.output_dir)
        model_dir = output_dir / "model"
        evaluation_dir = output_dir / "evaluation"
        predictions_dir = model_dir / "best_preds"
        
        # Create directories if they don't exist (only on main process)
        if local_rank == 0:
            model_dir.mkdir(parents=True, exist_ok=True)
            evaluation_dir.mkdir(parents=True, exist_ok=True)
            predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # Override config with remaining CLI arguments and directory paths
        config['training']['checkpoint_dir'] = str(model_dir)
        config['training']['evaluation_dir'] = str(evaluation_dir)
        config['training']['predictions_dir'] = str(predictions_dir)
        
               
        # Create model using refactored fine-tuning architecture
        if local_rank == 0:
            logging.info("Creating model...")
        
        model = create_model(config, args.checkpoint)
        model.to(device)
        
        if local_rank == 0:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            logging.info("✅ Model created successfully!")
            logging.info(f"Total parameters: {total_params:,}")
            logging.info(f"Trainable parameters: {trainable_params:,}")
            logging.info(f"Model moved to device: {device}")
            logging.info(f"Checkpoint loaded from: {args.checkpoint}")
        
        # Create dataloaders
        if local_rank == 0:
            logging.info(f"Creating dataloaders with split configuration: train={config['dataset']['train_split']:.1%}, val={config['dataset']['val_split']:.1%}, test={config['dataset']['test_split']:.1%}")
        
        train_loader, val_loader, test_loader = create_dataloaders(
            data_path=config['dataset']['data_path'],
            config=config,
            world_size=world_size,
            rank=global_rank
        )
        
        if local_rank == 0:
            train_samples = len(train_loader.dataset) if hasattr(train_loader.dataset, '__len__') else 'Unknown'
            val_samples = len(val_loader.dataset) if hasattr(val_loader.dataset, '__len__') else 'Unknown'
            test_samples = len(test_loader.dataset) if hasattr(test_loader.dataset, '__len__') else 'Unknown'
            logging.info("Dataloaders created successfully:")
            logging.info(f"\nTrain: {len(train_loader)} batches, {train_samples} samples\nVal: {len(val_loader)} batches, {val_samples} samples\nTest: {len(test_loader)} batches, {test_samples} samples")
            logging.info(f"Batch size: {config['training']['batch_size']}")
        
        # Create trainer (no checkpoint loading needed - weights loaded during model creation)
        trainer = Trainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            config=config,
            local_rank=local_rank,
            world_size=world_size,
        )      
        
        # Start training
        if local_rank == 0:
            logging.info("Starting training...")
        
        trainer.train(config['training']['max_epochs'])
        
        if local_rank == 0:
            logging.info("Training completed successfully!")
            
    except Exception as e:
        if local_rank == 0:
            logging.error(f"Training failed: {e}", exc_info=True)
        raise
    finally:
        # Cleanup Hydra (like the base model does)
        try:
            from hydra.core.global_hydra import GlobalHydra
            GlobalHydra.instance().clear()
        except:
            pass
        
        # Cleanup distributed training
        if world_size > 1:
            try:
                dist.destroy_process_group()
            except:
                pass


if __name__ == "__main__":
    main()
