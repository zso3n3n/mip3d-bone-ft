"""
Main training script for fine-tuning MedImageParse3D on bone segmentation.
Supports multi-node, multi-GPU training with FSDP.
"""

import os
import sys
import time
import argparse
import yaml
import torch
import torch.distributed as dist
from torch.utils.data import random_split
import subprocess

def install_detectron2():
    """Install detectron2 at runtime to avoid environment build issues."""
    try:
        import detectron2
        print("✅ Detectron2 already available")
        return
    except ImportError:
        pass
    
    # Only install on rank 0 to avoid conflicts
    if int(os.environ.get('RANK', 0)) == 0:
        print("📦 Installing detectron2...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--no-cache-dir",
                "git+https://github.com/MaureenZOU/detectron2-xyz.git@42121d75e10d9f858f3a91b6a39f5722c02868f0"
            ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            print("✅ Detectron2 installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install detectron2: {e}")
            sys.exit(1)
    
    # Wait for rank 0 to finish installation
    if 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1:
        # Simple barrier - wait a bit for installation to complete
        time.sleep(30)

# Install detectron2 before other imports that depend on it
install_detectron2()

# Add the local MedImageParse3d code path
current_dir = os.path.dirname(os.path.abspath(__file__))
mip3d_path = os.path.join(current_dir, 'MedImageParse3d')
sys.path.insert(0, mip3d_path)
print(f"✅ Added MedImageParse3d to Python path: {mip3d_path}")

from dataset import TotalSegKSHDataset
from model import MedImageParse3DFinetune
from trainer import FinetuneTrainer
from MedImageParse3d.modeling.seem import SEEMModel
import hydra
from hydra.core.global_hydra import GlobalHydra


def load_config(config_path: str) -> dict:
    """Load training configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_distributed():
    """Setup distributed training environment."""
    # Get environment variables set by AzureML
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    
    if world_size > 1:
        # Initialize distributed training
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank
        )
        torch.cuda.set_device(local_rank)
    
    return local_rank, world_size, rank


def create_model(config: dict, checkpoint_path: str = None) -> MedImageParse3DFinetune:
    """Create and initialize the fine-tuning model."""
    
    # Initialize Hydra for loading the base model
    GlobalHydra.instance().clear()
    
    # Use absolute path for configs with initialize_config_dir
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "MedImageParse3d/configs")
    
    hydra.initialize_config_dir(config_dir=config_path, job_name="finetune", version_base="1.1")
    cfg = hydra.compose(config_name="seem_model")
    
    # Create base model
    base_model = hydra.utils.instantiate(cfg, _convert_="object")
    
    # Load pretrained weights
    if checkpoint_path:
        base_model.load_pretrained(checkpoint_path)
    
    # Create fine-tuning model
    finetune_model = MedImageParse3DFinetune(
        base_model=base_model,
        num_bone_classes=config['model']['num_bone_classes'],
        freeze_components=config['model'].get('freeze_components', [])
    )
    
    return finetune_model


def create_datasets(config: dict):
    """Create training and validation datasets."""
    
    dataset_config = config['dataset']
    
    # Create full dataset
    full_dataset = TotalSegKSHDataset(
        data_path=dataset_config['data_path'],
        image_size=dataset_config['image_size'],
        slice_sampling=dataset_config['slice_sampling'],
        num_slices_per_volume=dataset_config['num_slices_per_volume'],
        augment=True,  # Always augment for training set
        modality=dataset_config['modality']
    )
    
    # Split into train/val
    total_size = len(full_dataset)
    val_size = int(total_size * dataset_config['val_split'])
    train_size = total_size - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(dataset_config['seed'])
    )
    
    # Create validation dataset with no augmentation
    val_dataset_clean = TotalSegKSHDataset(
        data_path=dataset_config['data_path'],
        image_size=dataset_config['image_size'],
        slice_sampling="center",  # Use center slices for validation
        num_slices_per_volume=dataset_config['num_slices_per_volume'],
        augment=False,  # No augmentation for validation
        modality=dataset_config['modality']
    )
    
    # Use only validation indices
    val_dataset_clean.samples = [val_dataset_clean.samples[i] for i in val_dataset.indices]
    
    return train_dataset, val_dataset_clean


def main():
    parser = argparse.ArgumentParser(description='Fine-tune MedImageParse3D for bone segmentation')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, help='Path to pretrained checkpoint')
    parser.add_argument('--resume', type=str, help='Path to resume training from')
    parser.add_argument('--data_path', type=str, help='Override dataset path')
    parser.add_argument('--output_dir', type=str, help='Override output directory')
    parser.add_argument('--run_name', type=str, help='Override logging run name')
    
    args = parser.parse_args()
    
    # Setup distributed training
    local_rank, world_size, global_rank = setup_distributed()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.data_path:
        config['dataset']['data_path'] = args.data_path
    if args.output_dir:
        config['training']['checkpoint_dir'] = args.output_dir
    
    # Auto-sync run name with job name
    if args.run_name:
        config['logging']['run_name'] = args.run_name
        if local_rank == 0:
            print(f"Using provided run name: {args.run_name}")
    elif 'AZUREML_JOB_NAME' in os.environ:
        config['logging']['run_name'] = os.environ['AZUREML_JOB_NAME']
        if local_rank == 0:
            print(f"Auto-synced run name with AzureML job name: {config['logging']['run_name']}")
    elif local_rank == 0:
        print(f"Using default run name from config: {config['logging']['run_name']}")
    
    # Print configuration on main process
    if local_rank == 0:
        print("Training Configuration:")
        print(yaml.dump(config, default_flow_style=False, indent=2))
        print(f"Distributed training: {world_size} processes")
        print(f"Local rank: {local_rank}, Global rank: {global_rank}")
    
    # Create model
    checkpoint_path = args.checkpoint or config['model'].get('pretrained_checkpoint')
    model = create_model(config, checkpoint_path)
    
    if local_rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = model.get_trainable_parameters()
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Percentage trainable: {100 * trainable_params / total_params:.2f}%")
    
    # Create datasets
    train_dataset, val_dataset = create_datasets(config)
    
    if local_rank == 0:
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
    
    # Create trainer
    trainer = FinetuneTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        local_rank=local_rank,
        world_size=world_size
    )
    
    # Resume training if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        if local_rank == 0:
            print(f"Resumed training from {args.resume}")
    
    # Start training
    if local_rank == 0:
        print("Starting training...")
    
    trainer.train()
    
    if local_rank == 0:
        print("Training completed!")


if __name__ == "__main__":
    main()
