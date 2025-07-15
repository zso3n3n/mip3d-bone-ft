"""
Fine-tuning trainer for MedImageParse3D bone segmentation model.
Supports distributed training, MLflow logging
"""

import logging
import time
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Dict, Any
import mlflow
import numpy as np
from collections import defaultdict
import nibabel as nib

from losses import SegmentationLoss
from metrics import SegmentationMetrics


class Trainer:
    """
    Trainer for fine-tuning MedImageParse3D model with distributed training support.
    
    Key features:
    - Distributed Data Parallel (DDP) training
    - Mixed precision training
    - MLflow experiment tracking
    - Component-wise optimizer with different learning rates
    - Robust checkpointing and recovery
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: Dict[str, Any],
        local_rank: int = 0,
        world_size: int = 1
    ):
        """
        Initialize trainer.
        
        Args:
            model: The fine-tuned model (weights should already be loaded)
            train_dataloader: Training data loader
            val_dataloader: Validation data loader  
            config: Training configuration
            local_rank: Local rank for distributed training
            world_size: Total number of processes
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.local_rank = local_rank

        # Use simplified logging
        self.logger = logging.getLogger()

        # Use torch.distributed.get_world_size() if available, otherwise fallback to parameter
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
        else:
            self.world_size = world_size
        self.device = torch.device(f'cuda:{local_rank}')
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        
        # Initialize best_metric based on monitor_metric direction
        monitor_metric = config['training'].get('monitor_metric', 'val_dice_score')
        monitor_mode = config['training'].get('monitor_mode', 'max')
        self.best_metric = float('-inf') if monitor_mode == 'max' else float('inf')
        
        # Setup DDP for distributed training
        if self.local_rank == 0:
            self.logger.info("Setting up DDP for distributed training")
        self._setup_ddp()
        if self.local_rank == 0:
            self.logger.info("DDP setup completed")
        
        # Setup loss and metrics
        if self.local_rank == 0:
            self.logger.info("Setting up loss function and metrics")
        self.loss_fn = SegmentationLoss(config['loss'])
        self.metrics = SegmentationMetrics()
        if self.local_rank == 0:
            self.logger.info("Loss function and metrics initialized")
        
        # Setup optimizer and scheduler (access underlying model if wrapped with DDP)
        if self.local_rank == 0:
            self.logger.info("Setting up optimizer and scheduler")
        
        # Access the underlying model for parameter grouping
        underlying_model = self.model.module if hasattr(self.model, 'module') else self.model
        self.optimizer, self.scheduler = self._setup_optimizer_and_scheduler(underlying_model)
        if self.local_rank == 0:
            self.logger.info("Optimizer and scheduler initialized")
        
        # Setup mixed precision training
        self.use_amp = config['training'].get('mixed_precision', True)
        if self.use_amp:
            self.scaler = GradScaler()
            if self.local_rank == 0:
                self.logger.info("Mixed precision training enabled")
        else:
            self.scaler = None
            if self.local_rank == 0:
                self.logger.info("Mixed precision training disabled")
        
        # Setup checkpointing
        checkpoint_dir = config['training'].get('checkpoint_dir', './checkpoints')
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Directory to save best validation predictions
        predictions_dir = config['training'].get('predictions_dir')
        if predictions_dir is not None:
            self.predictions_dir = Path(predictions_dir)
            if self.local_rank == 0:
                self.predictions_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.predictions_dir = None

        # Storage for latest validation predictions
        self.latest_predictions = []
        
    def _setup_ddp(self):
        """Setup Distributed Data Parallel."""
        self.model = self.model.to(self.device)
        
        if self.world_size > 1:
            # Get DDP config from training config
            ddp_config = self.config['training'].get('ddp', {})
            
            # Enable static graph for better performance
            self.model = DDP(
                self.model, 
                device_ids=[self.local_rank],
                find_unused_parameters=ddp_config.get('find_unused_parameters', False),
                static_graph=ddp_config.get('static_graph', True),
                gradient_as_bucket_view=ddp_config.get('gradient_as_bucket_view', True),
                broadcast_buffers=ddp_config.get('broadcast_buffers', True),
                bucket_cap_mb=ddp_config.get('bucket_cap_mb', 25)
            )
            if self.local_rank == 0:
                self.logger.info(f"DDP enabled with static graph on {self.world_size} processes")
        else:
            if self.local_rank == 0:
                self.logger.info("Single GPU training")
    
    def _setup_optimizer_and_scheduler(self, model):
        """Setup optimizer with component-specific learning rates and scheduler."""
        config = self.config['training']
        component_lr = config['optimizer']['component_lr']
        
        # Get frozen components from model config
        frozen_components = self.config['model'].get('freeze_components', [])
        
        # Track parameters that have been assigned to avoid duplicates
        assigned_params = set()
        param_groups = []
        
        # Helper function to add parameter group safely
        def add_param_group(params, lr, name):
            # Filter out already assigned parameters
            new_params = []
            for p in params:
                if id(p) not in assigned_params:
                    assigned_params.add(id(p))
                    new_params.append(p)
                else:
                    if self.local_rank == 0:
                        self.logger.warning(f"Parameter from {name} already assigned to another group, skipping")
            
            if new_params:  # Only add group if there are new parameters
                param_groups.append({
                    'params': new_params,
                    'lr': float(lr),
                    'name': name
                })
        
        # Define component mappings
        component_mappings = {
            'backbone': ['backbone'],
            'pixel_decoder': ['pixel_decoder'],
            'seg_predictor': ['seg_predictor'],
            'text_encoder': ['seg_predictor.text_encoder'], 
            'language_encoder': ['seg_predictor.language_encoder'],
            'bone_classifier': ['bone_classifier'],
            'object_existence_head': ['object_existence_head']
        }
        
        # Add parameters for each component
        for component_name, lr in component_lr.items():
            if component_name == 'default':
                continue
            
            # Skip frozen components
            if component_name in frozen_components:
                if self.local_rank == 0:
                    self.logger.info(f"Skipping frozen component: {component_name}")
                continue

            lr = float(lr)

            if component_name in component_mappings:
                for module_path in component_mappings[component_name]:
                    module = model
                    for part in module_path.split('.'):
                        if hasattr(module, part):
                            module = getattr(module, part)
                        else:
                            module = None
                            break
                    
                    if module is not None and hasattr(module, 'parameters'):
                        # Only add parameters that require gradients
                        params = [p for p in module.parameters() if p.requires_grad]
                        if params:
                            add_param_group(params, lr, component_name)
        
        # Collect remaining parameters for default group
        all_assigned = set(assigned_params)
        remaining_params = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in all_assigned:
                remaining_params.append(p)
        
        if remaining_params:
            param_groups.append({
                'params': remaining_params,
                'lr': float(component_lr.get('default', 1e-4)),
                'name': 'default'
            })
        
        # Log parameter group info
        if self.local_rank == 0:
            self.logger.info(f"Optimizer parameter groups:")
            for group in param_groups:
                self.logger.info(f"  {group['name']}: {len(group['params'])} parameters, lr={group['lr']}")
        
        # Create optimizer
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=config['optimizer']['weight_decay'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps']
        )
        
        # Create scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['scheduler'].get('T_max', config['max_epochs']),
            eta_min=float(config['scheduler']['eta_min'])
        )
        
        return optimizer, scheduler
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_metrics = defaultdict(float)
        num_batches = len(self.train_dataloader)
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(self.train_dataloader):
            batch_start_time = time.time()
            
            # Move batch to device
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            # Forward pass with autocast
            with autocast(enabled=self.use_amp):
                outputs = self.model(batch)
                loss_dict = self.loss_fn(outputs, batch)
                total_loss = loss_dict['total'] 
            
            # Backward pass
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total_loss.backward()
                self.optimizer.step()
            
            # Update metrics
            with torch.no_grad():
                predictions = outputs.get('pred_gmasks', outputs.get('predictions', {}).get('pred_gmasks'))
                if predictions is None:
                    self.logger.warning("No predictions found in model output")
                    predictions = torch.zeros_like(batch['mask'])
                
                batch_metrics = self.metrics.compute_batch_metrics(predictions, batch['mask'])

                # Store predictions for saving later (detach to avoid memory leak)
                if self.predictions_dir is not None:
                    for i in range(predictions.shape[0]):
                        self.latest_predictions.append({
                            'subject_id': batch['subject_id'][i],
                            'bone_name': batch['bone_name'][i],
                            'image': batch['image'][i].detach().cpu(),
                            'mask': batch['mask'][i].detach().cpu(),
                            'prediction': predictions[i].detach().cpu(),
                        })
                
                # Accumulate metrics
                for key, value in loss_dict.items():
                    if torch.is_tensor(value):
                        epoch_metrics[f'train_{key}_loss'] += value.item()
                    else:
                        epoch_metrics[f'train_{key}_loss'] += value
                
                for key, value in batch_metrics.items():
                    epoch_metrics[f'train_{key}_score'] += value
            
            # Log batch-level metrics
            batch_time = time.time() - batch_start_time
            log_interval = self.config['training'].get('log_every_n_steps', self.config['training'].get('log_interval', 50))
            if self.local_rank == 0 and batch_idx % log_interval == 0:
                self.logger.info(
                    f"Epoch {self.current_epoch}, Batch {batch_idx}/{num_batches}, "
                    f"Loss: {total_loss.item():.4f}, Time: {batch_time:.2f}s"
                )
            
            self.global_step += 1
        
        # Average metrics over batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        # Update learning rate
        self.scheduler.step()
        
        epoch_time = time.time() - start_time
        if self.local_rank == 0:
            self.logger.info(f"Training epoch {self.current_epoch} completed in {epoch_time:.2f}s")
        
        return dict(epoch_metrics)
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()

        epoch_metrics = defaultdict(float)
        num_batches = len(self.val_dataloader)

        # Reset latest predictions storage
        self.latest_predictions = []
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_dataloader):
                # Move batch to device
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                
                # Forward pass
                with autocast(enabled=self.use_amp):
                    outputs = self.model(batch)
                    loss_dict = self.loss_fn(outputs, batch)
                
                # Update metrics
                predictions = outputs.get('pred_gmasks', outputs.get('predictions', {}).get('pred_gmasks'))
                if predictions is None:
                    self.logger.warning("No predictions found in model output")
                    predictions = torch.zeros_like(batch['mask'])
                
                batch_metrics = self.metrics.compute_batch_metrics(predictions, batch['mask'])
                
                # Accumulate metrics
                for key, value in loss_dict.items():
                    if torch.is_tensor(value):
                        epoch_metrics[f'val_{key}_loss'] += value.item()
                    else:
                        epoch_metrics[f'val_{key}_loss'] += value
                
                for key, value in batch_metrics.items():
                    epoch_metrics[f'val_{key}_score'] += value

                # Store predictions for saving later (detach to avoid memory leak)
                if self.predictions_dir is not None:
                    batch_size = predictions.shape[0]
                    for i in range(batch_size):
                        self.latest_predictions.append({
                            'subject_id': batch['subject_id'][i],
                            'bone_name': batch['bone_name'][i],
                            'image': batch['image'][i].detach().cpu(),
                            'mask': batch['mask'][i].detach().cpu(),
                            'prediction': predictions[i].detach().cpu(),
                        })
        
        # Average metrics over batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        epoch_time = time.time() - start_time
        if self.local_rank == 0:
            self.logger.info(f"Validation epoch {self.current_epoch} completed in {epoch_time:.2f}s")
        
        return dict(epoch_metrics)
    
    def train(self, num_epochs: int):
        """Main training loop."""
        if self.local_rank == 0:
            self.logger.info(f"Starting main training loop for {num_epochs} epochs")
        
        try:
            for epoch in range(num_epochs):
                self.current_epoch = epoch
                
                # Set sampler epoch for distributed training
                if hasattr(self.train_dataloader, 'sampler') and hasattr(self.train_dataloader.sampler, 'set_epoch'):
                    self.train_dataloader.sampler.set_epoch(epoch)
                
                # Train epoch
                train_metrics = self.train_epoch()
                
                # Validate epoch
                val_metrics = self.validate_epoch()
                
                # Combine metrics
                all_metrics = {**train_metrics, **val_metrics}
                
                # Log metrics
                if self.local_rank == 0:
                    self._log_epoch_metrics(all_metrics)
                
                # Save checkpoint
                if self.local_rank == 0:
                    save_interval = self.config['training'].get('save_every_n_epochs', 1)
                    monitor_metric = self.config['training'].get('monitor_metric', 'val_dice_score')
                    monitor_mode = self.config['training'].get('monitor_mode', 'max')
                    
                    # Get the current value of the monitored metric
                    current_metric = val_metrics.get(monitor_metric, float('-inf') if monitor_mode == 'max' else float('inf'))
                    
                    # Check if current metric is better than best
                    if monitor_mode == 'max':
                        is_best = current_metric > self.best_metric
                    else:  # monitor_mode == 'min'
                        is_best = current_metric < self.best_metric
                    
                    if is_best:
                        self.best_metric = current_metric
                    
                    # Save if it's the right interval AND if it's the best model
                    if (epoch + 1) % save_interval == 0 and is_best:
                        self.save_checkpoint(epoch, all_metrics)
                        self._save_best_predictions()
                
                # Synchronize processes
                if self.world_size > 1:
                    dist.barrier()
        
        except Exception as e:
            if self.local_rank == 0:
                self.logger.error(f"Training failed: {e}")
            raise e
    
    def _log_epoch_metrics(self, metrics: Dict[str, float]):
        """Log metrics for the current epoch."""
        # Log to console
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.logger.info(f"Epoch {self.current_epoch} - {metric_str}")
        
        try:
            mlflow.log_metrics(metrics, step=self.current_epoch)
        except Exception as e:
            self.logger.warning(f"Failed to log metrics to MLflow: {e}")
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save training checkpoint."""
        # Get the underlying model (unwrap DDP if necessary)
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'global_step': self.global_step,
            'best_metric': self.best_metric
        }
        
        if self.use_amp and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path} on epoch {epoch}")

    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint for resuming training."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer and scheduler
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load training state
        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint['best_metric']
        
        # Load scaler if using mixed precision
        if self.use_amp and self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}")
        self.logger.info(f"Resuming from epoch {self.current_epoch}, global step {self.global_step}")

    def _save_best_predictions(self):
        """Save validation predictions for the current best model as 3D volumes."""
        if not self.latest_predictions:
            self.logger.warning("No predictions to save. Skipping best predictions saving.")
            return

        self.logger.info("Saving best validation predictions...")

        # Group predictions by subject and bone
        grouped = defaultdict(lambda: defaultdict(list))
        images = defaultdict(list)
        masks = defaultdict(lambda: defaultdict(list))

        for item in self.latest_predictions:
            subject_id = item['subject_id']
            bone_name = item['bone_name']
            # Each prediction is a 2D slice, shape (H, W)
            grouped[subject_id][bone_name].append(torch.sigmoid(item['prediction']).squeeze().numpy())
            masks[subject_id][bone_name].append(item['mask'].squeeze().numpy())
            images[subject_id].append(item['image'].squeeze().numpy())

        for subject_id in grouped:
            subject_dir = self.predictions_dir / subject_id
            subject_dir.mkdir(parents=True, exist_ok=True)

            # Save image volume (assume all slices are stacked along last axis)
            img_volume = np.stack(images[subject_id], axis=-1)  # shape (H, W, D)
            img_path = subject_dir / 'image.nii.gz'
            if not img_path.exists():
                nib.save(nib.Nifti1Image(img_volume, np.eye(4)), img_path)

            for bone_name in grouped[subject_id]:
                # Stack mask and prediction slices into 3D volumes
                mask_volume = np.stack(masks[subject_id][bone_name], axis=-1)
                pred_volume = np.stack(grouped[subject_id][bone_name], axis=-1)
                pred_bin = (pred_volume > 0.5).astype(np.uint8)

                gt_path = subject_dir / f"{bone_name}_mask.nii.gz"
                pred_path = subject_dir / f"pred_{bone_name}_mask.nii.gz"

                nib.save(nib.Nifti1Image(mask_volume.astype(np.uint8), np.eye(4)), gt_path)
                nib.save(nib.Nifti1Image(pred_bin, np.eye(4)), pred_path)

        self.logger.info(f"Best predictions saved to {self.predictions_dir}")

