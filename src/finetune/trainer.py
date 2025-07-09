"""
Trainer for MedImageParse3D bone segmentation fine-tuning.
"""

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload, BackwardPrefetch
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from typing import Dict
import logging
from pathlib import Path
import json
from tqdm import tqdm
import mlflow

from losses import SegmentationLoss
from metrics import SegmentationMetrics
from model import MedImageParse3DFinetune


class FinetuneTrainer:
    """Trainer for MedImageParse3D bone segmentation fine-tuning."""
    
    def __init__(
        self,
        model: MedImageParse3DFinetune,
        train_dataset: Dataset,
        val_dataset: Dataset,
        config: Dict,
        local_rank: int = 0,
        world_size: int = 1
    ):
        """
        Args:
            model: Fine-tuned MedImageParse3D model
            train_dataset: Training dataset
            val_dataset: Validation dataset
            config: Training configuration
            local_rank: Local rank for distributed training
            world_size: Total number of processes
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.local_rank = local_rank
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
        
        # Setup distributed training
        self._setup_distributed()
        
        # Setup loss and metrics
        self.loss_fn = SegmentationLoss(config['loss'])
        self.metrics = SegmentationMetrics()
        
        # Setup optimizer and scheduler
        self.optimizer, self.scheduler = self.model.configure_optimizers(config)
        
        # Setup mixed precision
        self.scaler = GradScaler() if config['training']['mixed_precision'] else None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Setup checkpointing
        self.checkpoint_dir = Path(config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training metrics tracking
        self.train_metrics = []
        self.val_metrics = []
        
        # Setup MLflow logger (only on main process)
        if self.local_rank == 0:
            try:
                mlflow.autolog()  # native AML ↔ MLflow bridge
                experiment_name = config.get('experiment_name', 'mip3d-bone-finetune')
                run_name = config.get('run_name') or os.environ.get('AZUREML_JOB_NAME', 'local-training')
                
                # Log configuration parameters
                mlflow.log_params(config)
                self.logger.info(f"MLflow logging initialized for experiment: {experiment_name}")
            except Exception as e:
                self.logger.warning(f"Failed to initialize MLflow logging: {e}")
                raise
    
    def _setup_distributed(self):
        """Setup distributed training."""
        self.model = self.model.to(self.device)
        
        if self.world_size > 1:
            # Use FSDP for large model distributed training
            if self.config.get('fsdp', {}).get('enabled', True):
                self._setup_fsdp()
            else:
                self.model = DDP(self.model, device_ids=[self.local_rank])
    
    def _setup_fsdp(self):
        """Setup Fully Sharded Data Parallel (FSDP)."""
        fsdp_config = self.config['fsdp']
        
        # Auto wrap policy
        auto_wrap_policy = size_based_auto_wrap_policy(
            min_num_params=int(fsdp_config['min_num_params'])
        )
        
        # CPU offload configuration
        cpu_offload = CPUOffload(offload_params=fsdp_config['cpu_offload'])
        
        # Mixed precision configuration
        mixed_precision = None
        if fsdp_config['mixed_precision']:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            mixed_precision = torch.distributed.fsdp.MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )
            self.scaler = ShardedGradScaler()
        
        # Backward prefetch
        backward_prefetch = BackwardPrefetch.BACKWARD_POST if fsdp_config['backward_prefetch'] == 'backward_post' else None
        
        # Wrap model with FSDP
        self.model = FSDP(
            self.model,
            auto_wrap_policy=auto_wrap_policy,
            cpu_offload=cpu_offload,
            mixed_precision=mixed_precision,
            backward_prefetch=backward_prefetch,
            forward_prefetch=fsdp_config['forward_prefetch'],
            limit_all_gathers=fsdp_config['limit_all_gathers'],
            use_orig_params=True
        )
        
        if fsdp_config['activation_checkpointing']:
            from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                checkpoint_wrapper,
                CheckpointImpl,
                apply_activation_checkpointing,
            )
            
            # Apply activation checkpointing
            apply_activation_checkpointing(
                self.model,
                checkpoint_wrapper_fn=checkpoint_wrapper,
                check_fn=lambda module: isinstance(module, (torch.nn.TransformerEncoderLayer, torch.nn.TransformerDecoderLayer))
            )
    
    def train_epoch(self, epoch: int, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch with enhanced logging."""
        self.model.train()
        
        total_loss = 0.0
        total_loss_components = {}
        total_metrics = {'dice': 0.0, 'iou': 0.0, 'sensitivity': 0.0, 'specificity': 0.0}
        num_batches = len(dataloader)
        
        # Setup progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=self.local_rank != 0)
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # Forward pass
            if self.scaler is not None:
                with autocast():
                    outputs = self.model(batch)
                    loss_dict = self.loss_fn(outputs, batch)
                    loss = loss_dict['total']
                    
                    # Scale loss for gradient accumulation
                    loss = loss / self.config['training']['accumulate_grad_batches']
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config['training']['accumulate_grad_batches'] == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1
            else:
                outputs = self.model(batch)
                loss_dict = self.loss_fn(outputs, batch)
                loss = loss_dict['total']
                
                # Scale loss for gradient accumulation
                loss = loss / self.config['training']['accumulate_grad_batches']
                
                # Backward pass
                loss.backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config['training']['accumulate_grad_batches'] == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
            
            # Update metrics
            total_loss += loss.item() * self.config['training']['accumulate_grad_batches']
            
            # Accumulate loss components
            for key, value in loss_dict.items():
                if key not in total_loss_components:
                    total_loss_components[key] = 0.0
                total_loss_components[key] += value.item() if isinstance(value, torch.Tensor) else value
            
            # Calculate batch metrics
            with torch.no_grad():
                batch_metrics = self.metrics.compute_batch_metrics(
                    outputs['predictions']['pred_gmasks'],
                    batch['mask']
                )
                for key, value in batch_metrics.items():
                    if key in total_metrics:
                        total_metrics[key] += value
            
            # Update progress bar
            if self.local_rank == 0:
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'dice': f"{batch_metrics['dice']:.4f}",
                    'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
                })
            
            # Log step-level metrics to MLflow (every N steps)
            if (self.global_step % self.config['training']['log_every_n_steps'] == 0 
                and self.local_rank == 0):
                try:
                    step_losses = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
                    mlflow.log_metrics({**step_losses, **batch_metrics}, step=self.global_step)
                except Exception as e:
                    self.logger.warning(f"Error logging step metrics to MLflow: {e}")
                    raise
            
            # Log metrics (original file-based logging)
            if self.global_step % self.config['training']['log_every_n_steps'] == 0 and self.local_rank == 0:
                self._log_metrics(loss_dict, batch_metrics, 'train')
        
        # Average metrics
        avg_loss = total_loss / num_batches
        avg_loss_components = {k: v / num_batches for k, v in total_loss_components.items()}
        avg_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        
        # Update scheduler
        self.scheduler.step()
        
        # Return combined results
        result = {**avg_loss_components, **avg_metrics}
        return result
    
    def validate_epoch(self, epoch: int, dataloader: DataLoader) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        total_loss_components = {}
        total_metrics = {'dice': 0.0, 'iou': 0.0, 'sensitivity': 0.0, 'specificity': 0.0}
        num_batches = len(dataloader)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Forward pass
                if self.scaler is not None:
                    with autocast():
                        outputs = self.model(batch)
                        loss_dict = self.loss_fn(outputs, batch)
                        loss = loss_dict['total']
                else:
                    outputs = self.model(batch)
                    loss_dict = self.loss_fn(outputs, batch)
                    loss = loss_dict['total']
                
                # Update loss
                total_loss += loss.item()
                
                # Accumulate loss components
                for key, value in loss_dict.items():
                    if key not in total_loss_components:
                        total_loss_components[key] = 0.0
                    total_loss_components[key] += value.item() if isinstance(value, torch.Tensor) else value
                
                # Calculate metrics
                batch_metrics = self.metrics.compute_batch_metrics(
                    outputs['predictions']['pred_gmasks'],
                    batch['mask']
                )
                for key, value in batch_metrics.items():
                    if key in total_metrics:
                        total_metrics[key] += value
        
        # Average metrics
        avg_loss = total_loss / num_batches
        avg_loss_components = {k: v / num_batches for k, v in total_loss_components.items()}
        avg_metrics = {k: v / num_batches for k, v in total_metrics.items()}
        
        # Log validation metrics
        if self.local_rank == 0:
            self._log_metrics(avg_loss_components, avg_metrics, 'val')
        
        # Return combined results
        result = {**avg_loss_components, **avg_metrics}
        return result
    
    def train(self):
        """Main training loop with MLflow integration."""
        self.logger.info(f"Starting training for {self.config['training']['max_epochs']} epochs")
        
        # Create dataloaders
        train_sampler = None
        val_sampler = None
        
        if self.world_size > 1:
            from torch.utils.data.distributed import DistributedSampler
            train_sampler = DistributedSampler(self.train_dataset, num_replicas=self.world_size, rank=self.local_rank)
            val_sampler = DistributedSampler(self.val_dataset, num_replicas=self.world_size, rank=self.local_rank)
        
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['training']['batch_size'],
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            **self.config['data_loading']
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['training']['batch_size'],
            sampler=val_sampler,
            shuffle=False,
            **self.config['data_loading']
        )
        
        try:
            # Training loop
            for epoch in range(self.current_epoch, self.config['training']['max_epochs']):
                self.current_epoch = epoch
                
                # Set sampler epoch for distributed training
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                
                # Train epoch
                train_metrics = self.train_epoch(epoch, train_loader)
                self.train_metrics.append(train_metrics)
                
                # Validate epoch
                val_metrics = None
                if epoch % self.config['training']['eval_every_n_epochs'] == 0:
                    val_metrics = self.validate_epoch(epoch, val_loader)
                    self.val_metrics.append(val_metrics)
                    
                    # Check for best model
                    monitor_metric = self.config['training'].get('monitor_metric', 'dice')
                    current_metric = val_metrics.get(monitor_metric, 0.0)
                    is_best = current_metric > self.best_metric
                    if is_best:
                        self.best_metric = current_metric
                    
                    # Save checkpoint
                    if self.local_rank == 0:
                        self._save_checkpoint(epoch, val_metrics, is_best)
                
                # Save regular checkpoint
                if epoch % self.config['training']['save_every_n_epochs'] == 0 and self.local_rank == 0:
                    self._save_checkpoint(epoch, train_metrics)
                
                # Log to MLflow
                if self.local_rank == 0:
                    try:
                        # Log all metrics together
                        epoch_metrics = {**train_metrics}
                        if val_metrics:
                            epoch_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
                        
                        mlflow.log_metrics(epoch_metrics, step=epoch)
                    except Exception as e:
                        self.logger.warning(f"Error logging epoch metrics to MLflow: {e}")
                        raise
                
                # Log epoch summary
                if self.local_rank == 0:
                    self.logger.info(f"Epoch {epoch}: Train Loss={train_metrics.get('total', 0):.4f}, "
                                   f"Train Dice={train_metrics.get('dice', 0):.4f}")
                    if val_metrics:
                        self.logger.info(f"Epoch {epoch}: Val Loss={val_metrics.get('total', 0):.4f}, "
                                       f"Val Dice={val_metrics.get('dice', 0):.4f}")
        finally:
            # MLflow run ends automatically in Azure ML
            pass
    
    def _log_metrics(self, loss_dict: Dict[str, torch.Tensor], metrics: Dict[str, float], phase: str):
        """Log metrics to console and file."""
        log_data = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'phase': phase,
            'losses': {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()},
            'metrics': metrics
        }
        
        # Log to file
        log_file = self.checkpoint_dir / f"{phase}_metrics.jsonl"
        with open(log_file, 'a') as f:
            f.write(json.dumps(log_data) + '\n')
    
    def _save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_metric': self.best_metric,
            'metrics': metrics,
            'config': self.config
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            monitor_metric = self.config['training'].get('monitor_metric', 'dice')
            self.logger.info(f"Saved best model at epoch {epoch} with {monitor_metric}={metrics.get(monitor_metric, 0):.4f}")
            
            # Log best model to MLflow
            if self.local_rank == 0:
                try:
                    mlflow.pytorch.log_model(self.model, "best_model")
                except Exception as e:
                    self.logger.warning(f"Error logging model to MLflow: {e}")
                    raise
        
        # Clean up old checkpoints
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Clean up old checkpoints, keeping only the top k."""
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        if len(checkpoints) > self.config['training']['save_top_k']:
            # Sort by epoch number
            checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
            # Remove oldest checkpoints
            for checkpoint in checkpoints[:-self.config['training']['save_top_k']]:
                checkpoint.unlink()
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint for resuming training."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint['best_metric']
        
        self.logger.info(f"Resumed training from epoch {self.current_epoch}")
