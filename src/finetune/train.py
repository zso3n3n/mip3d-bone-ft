"""
Main training script for MedImageParse3D bone segmentation fine-tuning.
"""

import os
import sys
import argparse
import hashlib
import json
import yaml
import torch
import torch.distributed as dist
import logging
import mlflow
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


# Add MedImageParse3d to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'MedImageParse3d'))

from dataset import create_dataloaders
from model import create_ft_model
from trainer import Trainer


def initialize_distributed_backend() -> tuple[int, int, int]:
    """Initialize distributed backend and return rank information."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size_from_env = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))

        if world_size_from_env < 1 or rank < 0 or rank >= world_size_from_env:
            raise ValueError(
                f"Invalid distributed rank configuration: RANK={rank}, "
                f"WORLD_SIZE={world_size_from_env}"
            )
        
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
        )
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, rank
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


def configure_mlflow(global_rank: int, logger: logging.Logger) -> bool:
    """Start MLflow tracking on rank zero only."""
    if global_rank != 0:
        return False

    tracking_uri = os.environ.get('MLFLOW_TRACKING_URI')
    if not tracking_uri:
        logger.warning(
            "MLFLOW_TRACKING_URI is not set; metrics will be written to durable output files"
        )
        return False

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(os.environ.get('MLFLOW_EXPERIMENT_NAME', 'mip3d-bone-ft'))
        mlflow.start_run(run_name=os.environ.get('RUN_ID'))
        return True
    except Exception as error:
        logger.warning("MLflow setup failed; continuing with local metrics: %s", error)
        return False


def write_run_manifest(
    output_dir: Path,
    config_path: Path,
    data_path: Path,
    checkpoint_path: Path,
    world_size: int,
    logger: logging.Logger,
) -> None:
    """Write immutable identifiers needed to reproduce a Kubernetes run."""
    config_bytes = config_path.read_bytes()
    manifest: Dict[str, Any] = {
        'run_id': os.environ.get('RUN_ID', output_dir.name),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'image': os.environ.get('TRAINING_IMAGE'),
        'kubernetes_job': os.environ.get('KUBERNETES_JOB_NAME'),
        'dataset_path': str(data_path),
        'dataset_version': os.environ.get('DATASET_VERSION'),
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_version': os.environ.get('CHECKPOINT_VERSION'),
        'config_path': str(config_path),
        'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'git_commit': os.environ.get('GIT_COMMIT'),
        'world_size': world_size,
    }
    manifest_path = output_dir / 'run.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    logger.info("Run manifest written to %s", manifest_path)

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
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Optional training checkpoint from which to resume',
    )
    parser.add_argument(
        '--max_epochs',
        type=int,
        default=None,
        help='Optional epoch-count override for validation runs',
    )
    
    args = parser.parse_args()
    
    # Load and validate configuration
    config = load_config(args.config)
    config['dataset']['data_path'] = args.data_path
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            raise ValueError("--max_epochs must be greater than zero")
        config['training']['max_epochs'] = args.max_epochs
    validate_config(config)
    
    # Make scheduler t-max equal max epochs
    config['training']['scheduler']['T_max'] = config['training']['max_epochs']

    # Setup distributed backend
    local_rank, world_size, global_rank = initialize_distributed_backend()

    # Setup Logger
    logger = logging.getLogger()
    if global_rank == 0:
        log_level = config.get('logging', {}).get('level', 'INFO').upper()
        logger.setLevel(getattr(logging, log_level, logging.INFO))
    else:
        logger.setLevel(logging.CRITICAL)

    # logger format
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    sys.stdout.flush()
    sys.stderr.flush()

    mlflow_enabled = configure_mlflow(global_rank, logger)
    if mlflow_enabled:
        for section in ["training", "model", "loss"]:
            if section in config:
                for key, value in _flatten(config[section], parent=section).items():
                    value_text = str(value)
                    mlflow.log_param(key, value_text[:250])
    
    try:
          
        # Setup device (backend already initialized, just get device reference)
        device = setup_device(local_rank)
        
        # Create output subdirectories
        output_dir = Path(args.output_dir)
        model_dir = output_dir / "model"
        evaluation_dir = output_dir / "evaluation"
        predictions_dir = output_dir / "preds"
        
        if global_rank == 0:
            model_dir.mkdir(parents=True, exist_ok=True)
            evaluation_dir.mkdir(parents=True, exist_ok=True)
            predictions_dir.mkdir(parents=True, exist_ok=True)
            write_run_manifest(
                output_dir=output_dir,
                config_path=Path(args.config),
                data_path=Path(args.data_path),
                checkpoint_path=Path(args.checkpoint),
                world_size=world_size,
                logger=logger,
            )

        if world_size > 1:
            dist.barrier()
        
        # Override config with remaining CLI arguments and directory paths
        config['training']['checkpoint_dir'] = str(model_dir)
        config['training']['evaluation_dir'] = str(evaluation_dir)
        config['training']['predictions_dir'] = str(predictions_dir)
        
               
        # Create model using refactored fine-tuning architecture
        if global_rank == 0:
            logger.info("Creating model...")
        
        model = create_model(config, args.checkpoint)
        model.to(device)
        
        if global_rank == 0:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            logger.info("✅ Model created successfully!")
            logger.info(f"Total parameters: {total_params:,}")
            logger.info(f"Trainable parameters: {trainable_params:,}")
            logger.info(f"Model moved to device: {device}")
            logger.info(f"Checkpoint loaded from: {args.checkpoint}")

        # Create dataloaders
        if global_rank == 0:
            logger.info(f"Creating dataloaders with split configuration: train={config['dataset']['train_split']:.1%}, val={config['dataset']['val_split']:.1%}, test={config['dataset']['test_split']:.1%}")

        train_loader, val_loader, test_loader = create_dataloaders(
            data_path=config['dataset']['data_path'],
            config=config,
            world_size=world_size,
            rank=global_rank
        )
        
        if global_rank == 0:
            train_samples = len(train_loader.dataset) if hasattr(train_loader.dataset, '__len__') else 'Unknown'
            val_samples = len(val_loader.dataset) if hasattr(val_loader.dataset, '__len__') else 'Unknown'
            test_samples = len(test_loader.dataset) if hasattr(test_loader.dataset, '__len__') else 'Unknown'
            logger.info(f"✅ Dataloaders created successfully | Train: {len(train_loader)} batches, {train_samples} samples | Val: {len(val_loader)} batches, {val_samples} samples | Test: {len(test_loader)} batches, {test_samples} samples")

        trainer = Trainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            config=config,
            local_rank=local_rank,
            world_size=world_size,
        )

        if args.resume_from:
            trainer.load_checkpoint(args.resume_from)
        
        trainer.train(config['training']['max_epochs'])
            
    except Exception as e:
        if global_rank == 0:
            logger.error(f"Job failed: {e}", exc_info=True)
        raise
    finally:
        try:
            from hydra.core.global_hydra import GlobalHydra
            GlobalHydra.instance().clear()
        except ImportError:
            logger.debug("Hydra cleanup is unavailable")

        if mlflow_enabled:
            mlflow.end_run()
        
        if world_size > 1 and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except RuntimeError:
                logger.warning("Distributed process group cleanup failed", exc_info=True)


if __name__ == "__main__":
    main()
