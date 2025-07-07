"""
Fine-tuning trainer for MedImageParse3D on bone segmentation.
Supports multi-GPU training with FSDP and gradient accumulation.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.fsdp import MixedPrecision
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

import wandb
from tqdm import tqdm
from typing import Dict

from dataset import TotalSegKSHDataset, collate_fn
from losses import SegmentationLoss
from metrics import SegmentationMetrics


class FinetuneTrainer:
    """Trainer class for fine-tuning MedImageParse3D."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataset: TotalSegKSHDataset,
        val_dataset: TotalSegKSHDataset,
        config: Dict,
        local_rank: int = 0,
        world_size: int = 1
    ):
        self.config = config
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{local_rank}")
        
        # Initialize distributed training
        if world_size > 1:
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                world_size=world_size,
                rank=local_rank
            )
            torch.cuda.set_device(local_rank)
        
        # Setup model with FSDP
        self.model = self._setup_fsdp_model(model)
        
        # Setup data loaders
        self.train_loader = self._create_dataloader(train_dataset, shuffle=True)
        self.val_loader = self._create_dataloader(val_dataset, shuffle=False)
        
        # Setup optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Setup loss and metrics
        self.criterion = SegmentationLoss(config['loss'])
        self.metrics = SegmentationMetrics()
        
        # Training state
        self.epoch = 0
        self.step = 0
        self.best_val_dice = 0.0
        
        # Setup logging
        if local_rank == 0:
            self._setup_logging()
    
    def _setup_fsdp_model(self, model: nn.Module) -> FSDP:
        """Setup model with Fully Sharded Data Parallel."""
        
        # Mixed precision policy
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )
        
        # Auto wrap policy for transformer layers
        auto_wrap_policy = transformer_auto_wrap_policy
        
        # Move model to device first
        model = model.to(self.device)
        
        if self.world_size > 1:
            model = FSDP(
                model,
                auto_wrap_policy=auto_wrap_policy,
                mixed_precision=mixed_precision_policy,
                device_id=self.local_rank,
                use_orig_params=True,  # For optimizer state dict compatibility
            )
        
        return model
    
    def _create_dataloader(self, dataset: TotalSegKSHDataset, shuffle: bool) -> DataLoader:
        """Create distributed data loader."""
        
        sampler = None
        if self.world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.local_rank,
                shuffle=shuffle
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.config['training']['num_workers'],
            pin_memory=True,
            collate_fn=collate_fn,
            drop_last=True
        )
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with different learning rates for different components."""
        
        # Separate parameters for different components
        backbone_params = []
        head_params = []
        text_encoder_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'language_encoder' in name or 'text' in name:
                text_encoder_params.append(param)
            else:
                head_params.append(param)
        
        # Different learning rates for different components
        lr_config = self.config['optimizer']['learning_rates']
        param_groups = [
            {'params': backbone_params, 'lr': lr_config['backbone']},
            {'params': head_params, 'lr': lr_config['head']}, 
            {'params': text_encoder_params, 'lr': lr_config['text_encoder']}
        ]
        
        optimizer_config = self.config['optimizer']
        if optimizer_config['type'] == 'adamw':
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=optimizer_config['weight_decay'],
                betas=optimizer_config['betas']
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_config['type']}")
            
        return optimizer
    
    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler."""
        
        scheduler_config = self.config['scheduler']
        
        if scheduler_config['type'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_config['max_epochs'],
                eta_min=scheduler_config['min_lr']
            )
        elif scheduler_config['type'] == 'polynomial':
            total_steps = len(self.train_loader) * scheduler_config['max_epochs']
            scheduler = torch.optim.lr_scheduler.PolynomialLR(
                self.optimizer,
                total_iters=total_steps,
                power=scheduler_config['power']
            )
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_config['type']}")
            
        return scheduler
    
    def _setup_logging(self):
        """Setup logging with wandb."""
        wandb.init(
            project=self.config['logging']['project_name'],
            name=self.config['logging']['run_name'],
            config=self.config
        )
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_losses = {'total': 0.0, 'segmentation': 0.0, 'object_existence': 0.0}
        epoch_metrics = {'dice': 0.0, 'iou': 0.0}
        
        num_batches = len(self.train_loader)
        accumulation_steps = self.config['training']['gradient_accumulation_steps']
        
        progress_bar = tqdm(
            self.train_loader, 
            desc=f"Epoch {self.epoch}",
            disable=self.local_rank != 0
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            with torch.cuda.amp.autocast():
                outputs = self.model(
                    {"image": batch['image'], "text": batch['text']},
                    mode="train"
                )
                
                # Compute loss
                loss_dict = self.criterion(outputs, batch)
                total_loss = loss_dict['total_loss'] / accumulation_steps
            
            # Backward pass with gradient accumulation
            total_loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0:
                # Gradient clipping
                if self.config['training']['max_grad_norm'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['training']['max_grad_norm']
                    )
                
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                if self.config['scheduler']['step_per_batch']:
                    self.scheduler.step()
                
                self.step += 1
            
            # Compute metrics
            with torch.no_grad():
                pred_masks = outputs['predictions']['pred_gmasks']
                gt_masks = batch['mask']
                
                batch_metrics = self.metrics.compute_batch_metrics(pred_masks, gt_masks)
                
                # Update epoch metrics
                for key in epoch_metrics:
                    epoch_metrics[key] += batch_metrics[key]
                
                # Update epoch losses
                for key in epoch_losses:
                    if key in loss_dict:
                        epoch_losses[key] += loss_dict[key].item()
            
            # Update progress bar
            if self.local_rank == 0:
                progress_bar.set_postfix({
                    'loss': f"{total_loss.item():.4f}",
                    'dice': f"{batch_metrics['dice']:.4f}",
                    'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
                })
        
        # Average metrics across epoch
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        # Scheduler step (if not step_per_batch)
        if not self.config['scheduler']['step_per_batch']:
            self.scheduler.step()
        
        return {**epoch_losses, **epoch_metrics}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        val_losses = {'total': 0.0, 'segmentation': 0.0, 'object_existence': 0.0}
        val_metrics = {'dice': 0.0, 'iou': 0.0}
        
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation", disable=self.local_rank != 0):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(
                    {"image": batch['image'], "text": batch['text']},
                    mode="eval"
                )
                
                # Compute loss
                loss_dict = self.criterion(outputs, batch)
                
                # Compute metrics
                pred_masks = outputs['predictions']['pred_gmasks']
                gt_masks = batch['mask']
                
                batch_metrics = self.metrics.compute_batch_metrics(pred_masks, gt_masks)
                
                # Update validation metrics
                for key in val_metrics:
                    val_metrics[key] += batch_metrics[key]
                
                # Update validation losses
                for key in val_losses:
                    if key in loss_dict:
                        val_losses[key] += loss_dict[key].item()
        
        # Average metrics across validation set
        for key in val_losses:
            val_losses[key] /= num_batches
        for key in val_metrics:
            val_metrics[key] /= num_batches
        
        return {**val_losses, **val_metrics}
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        if self.local_rank != 0:
            return
            
        checkpoint = {
            'epoch': self.epoch,
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_dice': self.best_val_dice,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_dir = self.config['training']['checkpoint_dir']
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{self.epoch}.pt")
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.step = checkpoint['step']
        self.best_val_dice = checkpoint['best_val_dice']
        
        print(f"Checkpoint loaded from {checkpoint_path}")
    
    def train(self):
        """Main training loop."""
        max_epochs = self.config['training']['max_epochs']
        
        for epoch in range(self.epoch, max_epochs):
            self.epoch = epoch
            
            # Set epoch for distributed sampler
            if hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(epoch)
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate()
            
            # Check for best model
            is_best = val_metrics['dice'] > self.best_val_dice
            if is_best:
                self.best_val_dice = val_metrics['dice']
            
            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_every'] == 0:
                self.save_checkpoint(is_best=is_best)
            
            # Logging
            if self.local_rank == 0:
                log_dict = {}
                for key, value in train_metrics.items():
                    log_dict[f"train/{key}"] = value
                for key, value in val_metrics.items():
                    log_dict[f"val/{key}"] = value
                
                log_dict['epoch'] = epoch
                log_dict['learning_rate'] = self.optimizer.param_groups[0]['lr']
                
                wandb.log(log_dict, step=self.step)
                
                print(f"\nEpoch {epoch}:")
                print(f"  Train - Loss: {train_metrics['total']:.4f}, Dice: {train_metrics['dice']:.4f}")
                print(f"  Val   - Loss: {val_metrics['total']:.4f}, Dice: {val_metrics['dice']:.4f}")
                print(f"  Best Val Dice: {self.best_val_dice:.4f}")
        
        # Cleanup
        if self.world_size > 1:
            dist.destroy_process_group()
