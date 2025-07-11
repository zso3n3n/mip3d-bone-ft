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
from collections import defaultdict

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
        self.best_metric = 0.0
        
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
        """Setup component-wise optimizer with different learning rates."""
        # Get component parameters from the model
        component_params = model.get_component_parameters()
        
        # Build parameter groups with component-specific learning rates
        param_groups = []
        
        # Use optimizer.component_lr from config, with fallback to learning_rates
        optimizer_config = self.config['training']['optimizer']
        lr_config = optimizer_config.get('component_lr', {})
        
        # Fallback to learning_rates if component_lr is not available
        if not lr_config:
            lr_config = self.config['training'].get('learning_rates', {})
        
        for component_name, params in component_params.items():
            if params:  # Only add non-empty parameter lists
                lr = lr_config.get(component_name, lr_config.get('default', 1e-4))
                # Ensure learning rate is a float
                lr = float(lr)
                param_groups.append({
                    'params': params,
                    'lr': lr,
                    'name': component_name
                })
                if self.local_rank == 0:
                    self.logger.info(f"Component '{component_name}': {len(params)} param groups, LR={lr}")
        
        # Create optimizer
        if optimizer_config['type'] == 'AdamW':
            # Ensure proper type conversion for optimizer parameters
            weight_decay = float(optimizer_config.get('weight_decay', 0.01))
            eps = float(optimizer_config.get('eps', 1e-8))
            betas = optimizer_config.get('betas', (0.9, 0.999))
            
            # Convert betas to tuple of floats if it's a list
            if isinstance(betas, list):
                betas = tuple(float(b) for b in betas)
            
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_config['type']}")
        
        # Create scheduler
        scheduler_config = self.config['training']['scheduler']
        if scheduler_config['type'] == 'cosine':
            T_max = int(scheduler_config['T_max'])
            eta_min = float(scheduler_config.get('eta_min', 0))
            
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=T_max,
                eta_min=eta_min
            )
        elif scheduler_config['type'] == 'step':
            step_size = int(scheduler_config['step_size'])
            gamma = float(scheduler_config.get('gamma', 0.1))
            
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=step_size,
                gamma=gamma
            )
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_config['type']}")
        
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
                
                # Accumulate metrics
                for key, value in loss_dict.items():
                    if torch.is_tensor(value):
                        epoch_metrics[f'train_{key}'] += value.item()
                    else:
                        epoch_metrics[f'train_{key}'] += value
                
                for key, value in batch_metrics.items():
                    epoch_metrics[f'train_{key}'] += value
            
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
                # Fixed: use the correct method name and extract predictions
                predictions = outputs.get('pred_gmasks', outputs.get('predictions', {}).get('pred_gmasks'))
                if predictions is None:
                    self.logger.warning("No predictions found in model output")
                    predictions = torch.zeros_like(batch['mask'])
                
                batch_metrics = self.metrics.compute_batch_metrics(predictions, batch['mask'])
                
                # Accumulate metrics
                for key, value in loss_dict.items():
                    if torch.is_tensor(value):
                        epoch_metrics[f'val_{key}'] += value.item()
                    else:
                        epoch_metrics[f'val_{key}'] += value
                
                for key, value in batch_metrics.items():
                    epoch_metrics[f'val_{key}'] += value
        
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
                    # Fixed: use consistent metric name
                    current_dice = val_metrics.get('val_dice', 0)
                    is_best = current_dice > self.best_metric
                    if is_best:
                        self.best_metric = current_dice
                    
                    self.save_checkpoint(epoch, all_metrics, is_best)
                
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
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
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
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_checkpoint.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best checkpoint saved with metric: {self.best_metric:.4f}")
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest_checkpoint.pt"
        torch.save(checkpoint, latest_path)
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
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