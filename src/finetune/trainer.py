"""
Fine-tuning trainer for MedImageParse3D bone segmentation model.
Supports distributed training, MLflow logging
Streams validation predictions to disk to avoid CPU OOM.
"""

import scipy.ndimage
import logging
import time
import random
import torch
import os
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
from async_prediction_saver import AsyncPredictionSaver


class Trainer:
    """
    Trainer for fine-tuning MedImageParse3D model with distributed training support.
    
    Key features:
    - Distributed Data Parallel (DDP) training
    - Mixed precision training
    - MLflow experiment tracking
    - Component-wise optimizer with different learning rates
    - Robust checkpointing and recovery
    - Streaming validation predictions to disk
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
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.local_rank = local_rank
        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
        self.best_epoch = None

        # logging
        self.logger = logging.getLogger()

        #set seed
        random.seed(self.config.get('dataset', {}).get('seed', 123))

        # world size
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
        else:
            self.world_size = world_size
        self.device = torch.device(f'cuda:{local_rank}')
        
        # training state
        self.current_epoch = 0
        self.global_step = 0
        
        # best metric tracking
        monitor_mode = config['training'].get('monitor_mode', 'max')
        self.best_metric = float('-inf') if monitor_mode == 'max' else float('inf')
        
        # setup DDP
        self.logger.info("Setting up DDP for distributed training")
        self._setup_ddp()
        self.logger.info("✅ DDP setup completed")
        
        # loss & metrics
        self.logger.info("Setting up loss function and metrics")

        batch = next(iter(self.train_dataloader))
        mask = batch['mask']
        num_pos = mask.sum().item()
        num_neg = mask.numel() - num_pos
        pos_weight = config['loss'].get('pos_weight', num_neg / (num_pos + 1e-6))
        self.loss_fn = SegmentationLoss(config['loss'], pos_weight=pos_weight)
        self.metrics = SegmentationMetrics(metric_list=config['training'].get('metrics', None), threshold=config['inference'].get('mask_threshold', 0.5))
        self.logger.info("✅ Loss function and metrics initialized")
        
        # optimizer & scheduler
        self.logger.info("Setting up optimizer and scheduler")
        base_model = self.model.module if hasattr(self.model, 'module') else self.model
        self.optimizer, self.scheduler = self._setup_optimizer_and_scheduler(base_model)
        self.logger.info("✅ Optimizer and scheduler initialized")
        
        # mixed precision
        self.use_amp = config['training'].get('use_amp', False)
        if self.use_amp:
            self.scaler = GradScaler(
                init_scale=2.**8,
                growth_factor=1.2,        
                backoff_factor=0.5,        
                growth_interval=2000 
            )
            self.logger.info("✅ Mixed precision training enabled")
        else:
            self.scaler = None
            self.logger.info("Mixed precision training disabled")
        
        self.checkpoint_dir = Path(config['training'].get('checkpoint_dir', './checkpoints'))
        if self.global_rank == 0:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        preds_dir = config['training'].get('predictions_dir')
        self.predictions_dir = Path(preds_dir) if preds_dir else None
        if self.global_rank == 0:
            if self.predictions_dir:
                self.predictions_dir.mkdir(parents=True, exist_ok=True)
                self.async_saver = AsyncPredictionSaver(
                    self.predictions_dir,
                    self.config,
                    self.logger,
                    queue_size=self.config['training'].get('async_save_queue_size', 10)
                )
                self.async_saver.start_worker()
            else:
                self.async_saver = None
                self.logger.warning(
                    "No predictions_dir configured; prediction saving is disabled"
                )
        else:
            self.async_saver = None

        if dist.is_initialized():
            dist.barrier()
    
    def _setup_ddp(self):
        """Setup Distributed Data Parallel."""
        self.model = self.model.to(self.device)
        if self.world_size > 1:
            ddp_conf = self.config['training'].get('ddp', {})
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                find_unused_parameters=ddp_conf.get('find_unused_parameters', True),
                static_graph=ddp_conf.get('static_graph', False),
                gradient_as_bucket_view=ddp_conf.get('gradient_as_bucket_view', False),
                broadcast_buffers=ddp_conf.get('broadcast_buffers', True),
                bucket_cap_mb=ddp_conf.get('bucket_cap_mb', 200)
            )
            self.logger.info(f"DDP enabled on {self.world_size} GPUs")
        else:
            self.logger.info("Single-GPU training")
    
    def _setup_optimizer_and_scheduler(self, model):
        """Setup optimizer with component-specific LRs and scheduler."""
        cfg = self.config['training']
        comp_lr = cfg['optimizer']['component_lr']
        frozen = self.config['model'].get('freeze_components', [])
        assigned = set()
        groups = []
        
        def add_group(params, lr, name):
            newp = [p for p in params if id(p) not in assigned]
            for p in newp:
                assigned.add(id(p))
            if newp:
                groups.append({'params': newp, 'lr': lr, 'name': name})
        
        mapping = {
            'backbone': ['backbone'],
            'pixel_decoder': ['pixel_decoder'],
            'seg_predictor': ['seg_predictor'],
            'text_encoder': ['seg_predictor.text_encoder'],
            'language_encoder': ['seg_predictor.language_encoder'],
            'bone_classifier': ['bone_classifier'],
            'object_existence_head': ['object_existence_head']
        }
        
        
        # Create parameter groups with their target learning rates
        for comp, lr in comp_lr.items():
            if comp == 'default' or comp in frozen:
                continue
            target_lr = float(lr)
            for path in mapping.get(comp, []):
                mod = model
                for part in path.split('.'):
                    mod = getattr(mod, part, None)
                    if mod is None:
                        break
                if mod:
                    params = [p for p in mod.parameters() if p.requires_grad]
                    if params:
                        add_group(params, target_lr, comp)
        
        # default group
        rem = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
        if rem:
            target_lr = float(comp_lr.get('default', 1e-4))
            add_group(rem, target_lr, 'default')
        
        # Create optimizer with target learning rates
        opt = torch.optim.AdamW(
            groups,
            weight_decay=cfg['optimizer']['weight_decay'],
            betas=cfg['optimizer']['betas'],
            eps=cfg['optimizer']['eps']
        )
        
        max_epochs = cfg['max_epochs']
        if cfg['scheduler'].get('type') == 'cosine':
            self.logger.info("Using CosineAnnealingLR scheduler")
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=max_epochs,
                eta_min=float(cfg['scheduler'].get('eta_min', 1e-5))
            )
        elif cfg['scheduler'].get('type') == 'step':
            self.logger.info("Using StepLR scheduler")
            sched = torch.optim.lr_scheduler.StepLR(
                opt,
                step_size=4,
                gamma=0.7
            )
        else:
            self.logger.info("Using no scheduler (constant learning rates)")
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda epoch: 1.0
            )
      
        return opt, sched
    
    def _reduce_epoch_metrics(
        self,
        metrics: Dict[str, float],
        batch_count: int,
    ) -> Dict[str, float]:
        """Reduce batch-weighted metrics across every distributed worker."""
        if self.world_size == 1:
            return {
                key: value / batch_count if batch_count else 0.0
                for key, value in metrics.items()
            }

        reduced: Dict[str, float] = {}
        for key, value in metrics.items():
            numerator = torch.tensor(value, dtype=torch.float64, device=self.device)
            denominator = torch.tensor(batch_count, dtype=torch.float64, device=self.device)
            dist.all_reduce(numerator, op=dist.ReduceOp.SUM)
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
            reduced[key] = (
                numerator.item() / denominator.item()
                if denominator.item() > 0
                else 0.0
            )
        return reduced

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_m = defaultdict(float)
        n = len(self.train_dataloader)
        start = time.time()

        # Log parameter info at start of epoch
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")
        
        # Store initial parameter values to check if they change
        if self.current_epoch == 0:
            self.initial_param_hash = {}
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.initial_param_hash[name] = param.data.clone()
        
        # Log learning rates at the start of each epoch
        self.logger.info(f"Learning rates at epoch {self.current_epoch}:")
        for i, group in enumerate(self.optimizer.param_groups):
            self.logger.info(f"  Group {i} ({group.get('name', 'unnamed')}): LR = {group['lr']:.8g}")
        
        for idx, batch in enumerate(self.train_dataloader):
            bstart = time.time()
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            with autocast(enabled=self.use_amp):
                out = self.model(batch)
                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
        
                if preds is not None:
                    pass
                else:
                    self.logger.warning("No predictions in train output; using zeros")
                    preds = torch.zeros_like(batch['mask'])

                losses = self.loss_fn(out, batch)
                total = losses['total']

            if not torch.isfinite(total):
                self.logger.error(f"Non-finite loss detected: {total}")
                self.logger.error(f"Loss components: {losses}")
                # Skip this batch instead of crashing
                continue
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.optimizer)
                
                # Clip gradients
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                                    
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                
                if not torch.isfinite(grad_norm) or grad_norm > 20.0:
                    self.logger.warning(f"Gradient norm warning: {grad_norm} - Skipping update")
                    self.optimizer.zero_grad()
                    continue
                    
                self.optimizer.step()
            
            with torch.no_grad():
                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
                if preds is None:
                    self.logger.warning("No predictions in train output; using zeros")
                    preds = torch.zeros_like(batch['mask'])

                bm = self.metrics.compute_batch_metrics(preds, batch['mask'])
                for k, v in losses.items():
                    epoch_m[f'train_{k}_loss'] += v.item() if torch.is_tensor(v) else v
                for k, v in bm.items():
                    epoch_m[f'train_{k}_score'] += v
            
            if self.global_rank == 0 and idx % self.config['training'].get('log_every_n_steps', 50) == 0:
                loss_components = []
                for k, v in losses.items():
                    if k != 'total':
                        loss_components.append(f"{k}: {v.item():.4f}")
                loss_str = ", ".join(loss_components)
                
                if self.config['training'].get('step_logging', False):
                    self._log_step_metrics(self.global_step, losses, bm)

                self.logger.info(f"E{self.current_epoch} B{idx}/{n} Loss {total:.4f} ({loss_str}) Gradient Norm: {grad_norm:.4f}")
            
            self.global_step += 1
        
        epoch_m = self._reduce_epoch_metrics(epoch_m, n)
        
        # Step scheduler
        self.scheduler.step()
        
        self.logger.info(f"Train epoch {self.current_epoch} done in {time.time()-start:.2f}s")
        self.logger.info(f"Train epoch {self.current_epoch} metrics: {dict(epoch_m)}")

        if hasattr(self, 'initial_param_hash'):
            changed_params = 0
            for name, param in self.model.named_parameters():
                if name in self.initial_param_hash and param.requires_grad:
                    if not torch.equal(param.data, self.initial_param_hash[name]):
                        changed_params += 1
            self.logger.debug(f"Parameters that changed this epoch: {changed_params}/{len(self.initial_param_hash)}")
    

        return dict(epoch_m)
    
    def validate_epoch(self) -> Dict[str, float]:
        """Run validation only to compute metrics (no streaming here)."""
        self.model.eval()
        epoch_m = defaultdict(float)
        n = len(self.val_dataloader)
        start = time.time()

        log_every = self.config['training'].get('log_every_n_steps', 50)

        with torch.no_grad():
            for idx, batch in enumerate(self.val_dataloader):
                bstart = time.time()
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

                with autocast(enabled=self.use_amp):
                    out = self.model(batch)
                    losses = self.loss_fn(out, batch)
                total = losses['total'] if 'total' in losses else list(losses.values())[0]

                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
                if preds is None:
                    self.logger.warning("No predictions in val output; using zeros")
                    preds = torch.zeros_like(batch['mask'])

                bm = self.metrics.compute_batch_metrics(preds, batch['mask'])
                for k, v in losses.items():
                    epoch_m[f'val_{k}_loss'] += v.item() if torch.is_tensor(v) else v
                for k, v in bm.items():
                    epoch_m[f'val_{k}_score'] += v

                if idx % log_every == 0:
                    loss_components = []
                    for k, v in losses.items():
                        if k != 'total':
                            loss_components.append(f"{k}: {v.item():.4f}")
                    loss_str = ", ".join(loss_components)
                    if self.global_rank == 0 and self.config['training'].get('step_logging', False):
                        self._log_val_step_metrics(self.global_step, losses, bm)

                    self.logger.info(f"E{self.current_epoch} B{idx}/{n} ValLoss {total:.4f} ({loss_str})")

        epoch_m = self._reduce_epoch_metrics(epoch_m, n)
        self.logger.info(f"Val epoch {self.current_epoch} done in {time.time()-start:.2f}s")
        self.logger.info(f"Val epoch {self.current_epoch} metrics: {dict(epoch_m)}")
        return dict(epoch_m)
    
    def save_predictions_async(self, epoch: int):
        """
        Collect prediction data and queue it for async saving.
        This method returns quickly to avoid blocking training.
        """
        if self.global_rank != 0 or not self.async_saver:
            return
        
        if not self.predictions_dir:
            self.logger.warning("No predictions_dir configured, skipping prediction saving")
            return

        num_subjects = self.config['training'].get('num_save_subjects', 3)
        self.logger.info(f"Collecting {num_subjects} predictions for async saving...")
        
        # Collect prediction data (same logic as before, but store in memory)
        prediction_data = self._collect_prediction_data(num_subjects)
        
        # Queue for async saving
        success = self.async_saver.queue_prediction_save(epoch, prediction_data)
        if success:
            self.logger.info(f"Predictions for epoch {epoch} queued for async saving")
        else:
            self.logger.warning(f"Failed to queue predictions for epoch {epoch} - queue full")

    def _collect_prediction_data(self, num_subjects: int) -> Dict[str, Any]:
        """Collect all prediction data needed for saving."""
        self.model.eval()
        mask_threshold = self.config['inference'].get('mask_threshold', 0.5)
        prediction_loader = DataLoader(
            self.val_dataloader.dataset,
            batch_size=self.val_dataloader.batch_size or 1,
            shuffle=False,
            num_workers=0,
            collate_fn=self.val_dataloader.collate_fn,
            pin_memory=False,
        )

        # 1. First pass: collect metadata
        subject_slices = defaultdict(set)
        subject_image_paths = {}
        subject_mask_paths = defaultdict(dict)
        
        for batch in prediction_loader:
            for i in range(len(batch['subject_id'])):
                subj = str(batch['subject_id'][i])
                z = int(batch['slice_idx'][i].item())
                subject_slices[subj].add(z)
                if subj not in subject_image_paths:
                    subject_image_paths[subj] = batch['image_path'][i] if 'image_path' in batch else None
                bone = str(batch['bone_name'][i])
                if (bone not in subject_mask_paths[subj]) and ('mask_path' in batch):
                    subject_mask_paths[subj][bone] = batch['mask_path'][i]

        # 2. Random sampling
        all_subjects = list(subject_slices.keys())
        if num_subjects is not None and num_subjects < len(all_subjects):
            selected_subjects = set(random.sample(all_subjects, num_subjects))
        else:
            selected_subjects = set(all_subjects)

        # 3. Collect predictions
        subject_num_slices = {subj: max(zs) + 1 for subj, zs in subject_slices.items()}
        subject_pred_masks = {}

        with torch.no_grad():
            for batch in prediction_loader:
                batch_subjects = [str(sid) for sid in batch['subject_id']]
                if not any(subj in selected_subjects for subj in batch_subjects):
                    continue

                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

                with autocast(enabled=self.use_amp):
                    out = self.model(batch)
                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
                
                if preds is None:
                    raise ValueError("No predictions found in model output")
                
                preds = torch.sigmoid(preds)
                batch_size = preds.shape[0]
                
                for i in range(batch_size):
                    subj = str(batch['subject_id'][i])
                    if subj not in selected_subjects:
                        continue

                    bone = str(batch['bone_name'][i])
                    z = int(batch['slice_idx'][i].item())

                    pred_np = preds[i].detach().cpu().numpy()
                    pred_np = np.squeeze(pred_np)
                    pred_np = (pred_np > mask_threshold).astype(np.uint8)

                    if (subj, bone) not in subject_pred_masks:
                        if pred_np.ndim != 2:
                            raise ValueError(f"Expected 2D mask after squeeze, got shape {pred_np.shape}")
                        H, W = pred_np.shape
                        D = subject_num_slices[subj]
                        subject_pred_masks[(subj, bone)] = np.zeros((H, W, D), dtype=np.uint8)

                    subject_pred_masks[(subj, bone)][:, :, z] = pred_np

        return {
            'subject_pred_masks': subject_pred_masks,
            'subject_image_paths': {subj: path for subj, path in subject_image_paths.items() if subj in selected_subjects},
            'subject_mask_paths': {subj: masks for subj, masks in subject_mask_paths.items() if subj in selected_subjects}
        }    

    def _log_epoch_metrics(self, metrics: Dict[str, float]):
        """Log metrics with retry and batching."""
        metrics_file = self.checkpoint_dir / f"metrics_epoch_{self.current_epoch}.json"
        import json
        with open(metrics_file, 'w') as metrics_stream:
            json.dump(metrics, metrics_stream, indent=2, sort_keys=True)

        if self.global_rank != 0:
            return

        try:
            # Log in smaller batches to avoid timeouts
            batch_size = 10
            metric_items = list(metrics.items())
            for i in range(0, len(metric_items), batch_size):
                batch = dict(metric_items[i:i+batch_size])
                mlflow.log_metrics(batch, step=self.current_epoch)
            self.logger.debug(f"✅ MLflow epoch metrics logged successfully")
        except Exception as e:
            self.logger.error(f"❌ MLflow logging failed, saving locally: {e}")

    def _log_step_metrics(self, step: int, losses: dict, scores: dict):
        """Log lightweight metrics to MLflow every n steps."""
        if self.global_rank != 0 or not os.environ.get('MLFLOW_TRACKING_URI'):
            return
        metrics = {
            'step_total_loss': losses.get('total', 0.0)
        }
        # Directly get dice score if it exists
        if 'dice_score' in scores:
            metrics['step_dice_score'] = scores['dice_score']
        
        try:
            mlflow.log_metrics(metrics, step=step)
        except Exception as e:
            self.logger.warning(f"MLflow step log failed: {e}")

    def _log_val_step_metrics(self, step: int, losses: dict, scores: dict):
        """Log lightweight validation metrics to MLflow every n steps."""
        if self.global_rank != 0 or not os.environ.get('MLFLOW_TRACKING_URI'):
            return
        metrics = {
            'val_step_total_loss': losses.get('total', 0.0)
        }
        # Directly get dice score if it exists
        if 'dice_score' in scores:
            metrics['val_step_dice_score'] = scores['dice_score']
        
        try:
            mlflow.log_metrics(metrics, step=step)
        except Exception as e:
            self.logger.warning(f"MLflow val step log failed: {e}")

    def log_async_status(self):
        """Log status of async prediction saving."""
        if self.async_saver:
            queue_size = self.async_saver.get_queue_size()
            is_active = self.async_saver.active_saves.is_set()
            self.logger.info(f"Async saver: queue={queue_size}, active={is_active}")
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        if self.global_rank != 0:
            return

        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        chk = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'global_step': self.global_step,
            'best_metric': self.best_metric
        }
        if self.use_amp and self.scaler:
            chk['scaler_state_dict'] = self.scaler.state_dict()
        
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        temporary_path = path.with_suffix(f"{path.suffix}.tmp")
        torch.save(chk, temporary_path)
        os.replace(temporary_path, path)
        self.logger.info("Checkpoint committed to %s", path)
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint}")

        chk = torch.load(checkpoint, map_location=self.device)
        model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_load.load_state_dict(chk['model_state_dict'])
        self.optimizer.load_state_dict(chk['optimizer_state_dict'])
        self.scheduler.load_state_dict(chk['scheduler_state_dict'])
        self.current_epoch = chk['epoch'] + 1
        self.global_step = chk['global_step']
        self.best_metric = chk['best_metric']
        if self.use_amp and self.scaler and 'scaler_state_dict' in chk:
            self.scaler.load_state_dict(chk['scaler_state_dict'])
        self.logger.info(f"Resumed from checkpoint {checkpoint} at epoch {self.current_epoch}")


    def train(self, num_epochs: int):
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.debug(f"Training config: {self.config}")

        try:
            for epoch in range(self.current_epoch, num_epochs):
                self.current_epoch = epoch
                self.logger.info(f"{'='*20} Start Epoch {epoch}/{num_epochs-1} {'='*20} ")
                
                # set DDP seed
                if hasattr(self.train_dataloader, 'sampler') and hasattr(self.train_dataloader.sampler, 'set_epoch'):
                    self.train_dataloader.sampler.set_epoch(epoch)
                
                # Synchronize before training
                if self.world_size > 1:
                    dist.barrier()
                    
                try:
                    train_m = self.train_epoch()
                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        self.logger.error(f"CUDA OOM in train epoch {epoch}: {e}")
                        torch.cuda.empty_cache()
                    else:
                        self.logger.error(f"Error in train epoch {epoch}: {e}")
                    raise
                
                # Synchronize after training
                if self.world_size > 1:
                    dist.barrier()
                    
                val_m   = self.validate_epoch()

                # Synchronize after validation
                if self.world_size > 1:
                    dist.barrier()

                all_m   = {**train_m, **val_m}
                                 
                if self.global_rank == 0:
                    mon     = self.config['training'].get('monitor_metric', 'val_dice_score')
                    mode    = self.config['training'].get('monitor_mode', 'max')
                    cur     = val_m.get(mon, float('-inf') if mode=='max' else float('inf'))
                    improved = (cur > self.best_metric) if mode=='max' else (cur < self.best_metric)
                    self._log_epoch_metrics(all_m)

                    if improved and ((self.current_epoch % self.config['training'].get('checkpoint_n_epochs',5) == 0) or (self.current_epoch == num_epochs - 1)):
                        self.logger.info(f"🥇 New best {mon}: {cur:.4f} (prev: {self.best_metric:.4f})")
                        self.best_metric = cur
                        self.best_epoch = epoch
                        self.save_checkpoint(epoch, all_m)
                        self.save_predictions_async(epoch)
                        self.log_async_status()
                        self.logger.info(f"💾 Checkpoint saved and predictions queued for epoch {epoch}")

                    elif not improved and ((self.current_epoch % self.config['training'].get('checkpoint_n_epochs',5) == 0) or (self.current_epoch == num_epochs - 1)):
                        self.logger.info(f"⏳ No improvement in {mon}: {cur:.4f} (best: {self.best_metric:.4f})")
            
                # Final synchronization for the epoch
                if self.world_size > 1:
                    dist.barrier()

            if self.global_rank == 0 and self.async_saver:
                self.logger.info("Waiting for async prediction saves to complete...")
                self.log_async_status()
                if self.async_saver.wait_for_completion(timeout=self.config['training'].get('async_save_timeout', 120)):
                    self.logger.info("All async saves completed successfully")
                else:
                    raise RuntimeError("Prediction saves did not complete before job exit")
                
                self.log_async_status()
                self.async_saver.stop_worker()
        

            self.logger.info(f"🏁 Training completed. Best {self.config['training'].get('monitor_metric', 'val_dice_score')}: {self.best_metric:.4f} at epoch {self.best_epoch} 🏁")

        except Exception as e:
            self.logger.error(f"Training failed at epoch {self.current_epoch}: {e}")

            if self.world_size > 1 and dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except:
                    pass

            # Clean shutdown of async saver
            if self.global_rank == 0 and self.async_saver:
                self.async_saver.stop_worker()
            raise
    
    def __del__(self):
        """Ensure async saver is properly shut down."""
        if hasattr(self, 'async_saver') and self.async_saver:
            self.async_saver.stop_worker()