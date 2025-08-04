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
import shutil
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
        # Calculate pos_weight for BCEWithLogitsLoss (object existence)
        batch = next(iter(self.train_dataloader))
        mask = batch['mask']
        num_pos = mask.sum().item()
        num_neg = mask.numel() - num_pos
        pos_weight = config['loss'].get('pos_weight', num_neg / (num_pos + 1e-6))
        self.loss_fn = SegmentationLoss(config['loss'], pos_weight=pos_weight)
        self.metrics = SegmentationMetrics(metric_list=config['evaluation'].get('metrics', None), threshold=config['inference'].get('mask_threshold', 0.5))
        self.logger.info("✅ Loss function and metrics initialized")
        
        # optimizer & scheduler
        self.logger.info("Setting up optimizer and scheduler")
        base_model = self.model.module if hasattr(self.model, 'module') else self.model
        self.optimizer, self.scheduler = self._setup_optimizer_and_scheduler(base_model)
        self.logger.info("✅ Optimizer and scheduler initialized")
        
        # mixed precision
        self.use_amp = config['training'].get('mixed_precision', True)
        if self.use_amp:
            self.scaler = GradScaler(
                init_scale=2.**16,         # Start with higher scale for stability
                growth_factor=2.0,         # How quickly to increase scale
                backoff_factor=0.5,        # How quickly to decrease scale
                growth_interval=1000       # How often to update scale
            )
            self.logger.info("✅ Mixed precision training enabled")
        else:
            self.scaler = None
            self.logger.info("Mixed precision training disabled")
        
        # checkpoints
        self.checkpoint_dir = Path(config['training'].get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # where to stream out validation predictions
        preds_dir = config['training'].get('predictions_dir')
        self.predictions_dir = Path(preds_dir)
        if self.global_rank == 0:
            self.predictions_dir.mkdir(parents=True, exist_ok=True)
    
    def _setup_ddp(self):
        """Setup Distributed Data Parallel."""
        self.model = self.model.to(self.device)
        if self.world_size > 1:
            ddp_conf = self.config['training'].get('ddp', {})
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                find_unused_parameters=ddp_conf.get('find_unused_parameters', False),
                static_graph=ddp_conf.get('static_graph', True),
                gradient_as_bucket_view=ddp_conf.get('gradient_as_bucket_view', True),
                broadcast_buffers=ddp_conf.get('broadcast_buffers', True),
                bucket_cap_mb=ddp_conf.get('bucket_cap_mb', 25)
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
        for comp, lr in comp_lr.items():
            if comp == 'default' or comp in frozen:
                continue
            lr = float(lr)
            for path in mapping.get(comp, []):
                mod = model
                for part in path.split('.'):
                    mod = getattr(mod, part, None)
                    if mod is None:
                        break
                if mod:
                    params = [p for p in mod.parameters() if p.requires_grad]
                    if params:
                        add_group(params, lr, comp)
        
        # default group
        rem = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
        if rem:
            add_group(rem, float(comp_lr.get('default', 1e-4)), 'default')
        
        opt = torch.optim.AdamW(
            groups,
            weight_decay=cfg['optimizer']['weight_decay'],
            betas=cfg['optimizer']['betas'],
            eps=cfg['optimizer']['eps']
        )

        # Scheduler setup
        warmup_epochs = cfg['scheduler'].get('warmup_epochs', 0)
        schedulers = []
        milestones = []

        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=cfg['scheduler'].get('warmup_start_factor', 0.1),
                end_factor=1.0,
                total_iters=warmup_epochs
            )
            schedulers.append(warmup_scheduler)
            milestones.append(warmup_epochs)

        # Adjust T_max for cosine scheduler when using warmup
        max_epochs = cfg.get('max_epochs', cfg['scheduler'].get('T_max', 50))
        cosine_t_max = max_epochs - warmup_epochs if warmup_epochs > 0 else max_epochs
        
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=cosine_t_max,
            eta_min=float(cfg['scheduler']['eta_min'])
        )
        schedulers.append(cosine_scheduler)

        if warmup_epochs > 0:
            sched = torch.optim.lr_scheduler.SequentialLR(
                opt,
                schedulers=schedulers,
                milestones=milestones
            )
        else:
            sched = cosine_scheduler
        
        return opt, sched
    
    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_m = defaultdict(float)
        n = len(self.train_dataloader)
        start = time.time()
        
        for idx, batch in enumerate(self.train_dataloader):
            bstart = time.time()
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

            mask = batch['mask']
            self.logger.debug(f"GT Mask stats: min={mask.min().item()}, max={mask.max().item()}, mean={mask.float().mean().item()}, dtype={mask.dtype}")

            img = batch['image']
            self.logger.debug(f"Input image stats: min={img.min().item()}, max={img.max().item()}, mean={img.mean().item()}, std={img.std().item()}")

            
            with autocast(enabled=self.use_amp):
                out = self.model(batch)
                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
        
                if preds is not None:
                    self.logger.debug(f"Raw preds stats: min={preds.min().item()}, max={preds.max().item()}, mean={preds.mean().item()}, dtype={preds.dtype}")
                else:
                    self.logger.warning("No predictions in train output; using zeros")
                    preds = torch.zeros_like(batch['mask'])

                losses = self.loss_fn(out, batch)
                total = losses['total']

            if not torch.isfinite(total) and self.local_rank == 0:
                self.logger.error(f"Non-finite loss detected: {total}")
                raise ValueError("Non-finite loss encountered!")
            
            self.optimizer.zero_grad()
            if self.use_amp:
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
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
                self._log_step_metrics(self.global_step, losses, bm)
                self.logger.info(f"E{self.current_epoch} B{idx}/{n} Loss {total:.4f} ({loss_str})")            
            
            self.global_step += 1
        
        # average + LR step
        for k in epoch_m:
            epoch_m[k] /= n
        self.scheduler.step()
        self.logger.info(f"Train epoch {self.current_epoch} done in {time.time()-start:.2f}s")
        self.logger.info(f"Train epoch {self.current_epoch} metrics: {dict(epoch_m)}")
    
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
                    self._log_val_step_metrics(self.global_step, losses, bm)
                    self.logger.info(f"E{self.current_epoch} B{idx}/{n} ValLoss {total:.4f} ({loss_str})")

        for k in epoch_m:
            epoch_m[k] /= n
        self.logger.info(f"Val epoch {self.current_epoch} done in {time.time()-start:.2f}s")
        self.logger.info(f"Val epoch {self.current_epoch} metrics: {dict(epoch_m)}")
        return dict(epoch_m)
    
    def save_predictions(self, epoch: int):
        """
        Save subjects' full image, GT mask, and prediction as volumes for viewer compatibility.
        Optimized: single pass for metadata and predictions, early filtering, batch filtering.
        """
        if self.global_rank != 0:
            return
        
        if not self.predictions_dir:
            self.logger.warning("No predictions_dir configured, skipping prediction saving")
            return

        out_dir = self.predictions_dir / f"epoch_{epoch}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Saving predictions to {out_dir}")
        

        num_subjects = self.config['dataset'].get('validation_subject_viewer', 10)
        self.logger.info(f"Streaming out {num_subjects} random predictions to disk for viewing…")
        self.model.eval()

        mask_threshold = self.config['inference'].get('mask_threshold', 0.5)

        # 1. First pass: collect all subject IDs and slice indices
        subject_slices = defaultdict(set)
        subject_image_paths = {}
        subject_mask_paths = defaultdict(dict)
        for batch in self.val_dataloader:
            for i in range(len(batch['subject_id'])):
                subj = str(batch['subject_id'][i])
                z = int(batch['slice_idx'][i].item())
                subject_slices[subj].add(z)
                if subj not in subject_image_paths:
                    subject_image_paths[subj] = batch['image_path'][i] if 'image_path' in batch else None
                bone = str(batch['bone_name'][i])
                if (bone not in subject_mask_paths[subj]) and ('mask_path' in batch):
                    subject_mask_paths[subj][bone] = batch['mask_path'][i]

        # 2. Random sampling of subjects
        all_subjects = list(subject_slices.keys())
        if num_subjects is not None and num_subjects < len(all_subjects):
            selected_subjects = set(random.sample(all_subjects, num_subjects))
        else:
            selected_subjects = set(all_subjects)
        
        self.logger.info(f"Saving predictions for subjects: {selected_subjects}")

        # 3. Precompute number of slices for each subject
        subject_num_slices = {subj: max(zs) + 1 for subj, zs in subject_slices.items()}

        # 4. Copy original image to subject dir
        for subj in selected_subjects:
            subj_dir = out_dir / subj
            orig_img_path = subject_image_paths.get(subj)
            subj_dir.mkdir(parents=True, exist_ok=True)
            if orig_img_path is not None and os.path.exists(orig_img_path):
                shutil.copy(orig_img_path, str(subj_dir / "image.nii.gz"))
                self.logger.info(f"Copied original image for subject {subj} to {subj_dir / 'image.nii.gz'}")
            else:
                self.logger.warning(f"Original image not found for subject {subj}, skipping copy.")

        # 5. Single pass: accumulate predictions and metadata for selected subjects only
        subject_pred_masks = {}
        with torch.no_grad():
            for batch in self.val_dataloader:
                # Filter batch for selected subjects
                batch_subjects = [str(sid) for sid in batch['subject_id']]
                if not any(subj in selected_subjects for subj in batch_subjects):
                    continue  # Skip batch if no selected subjects

                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

                with autocast(enabled=self.use_amp):
                    out = self.model(batch)
                preds = out.get('pred_gmasks', out.get('predictions', {}).get('pred_gmasks'))
                if preds is None:
                    self.logger.warning("No predictions in batch; using zeros")
                    raise ValueError("No predictions found in model output")
                else:
                    preds = torch.sigmoid(preds)  # Convert logits to probabilities

                batch_size = preds.shape[0]
                for i in range(batch_size):
                    subj = str(batch['subject_id'][i])
                    if subj not in selected_subjects:
                        continue  # Only process selected subjects

                    bone = str(batch['bone_name'][i])
                    z = int(batch['slice_idx'][i].item())

                    pred_np = preds[i].detach().cpu().numpy()
                    pred_np = np.squeeze(pred_np)  # Remove all singleton dimensions

                    self.logger.debug(f"{subj} {bone} raw preds: min={preds[i].min()}, max={preds[i].max()}, mean={preds[i].mean()}, nonzero={(preds[i]>0).sum()}")

                    # Threshold to binary mask
                    pred_np = (pred_np > mask_threshold).astype(np.uint8)

                    # Initialize accumulator before shape check/assignment
                    if (subj, bone) not in subject_pred_masks:
                        if pred_np.ndim != 2:
                            raise ValueError(f"Expected 2D mask after squeeze, got shape {pred_np.shape} for subject {subj}, bone {bone}, slice {z}")
                        H, W = pred_np.shape
                        D = subject_num_slices[subj]
                        subject_pred_masks[(subj, bone)] = np.zeros((H, W, D), dtype=np.uint8)

                    # Shape check before assignment
                    if pred_np.shape != subject_pred_masks[(subj, bone)][:, :, z].shape:
                        self.logger.error(
                            f"Shape mismatch: pred_np {pred_np.shape} vs accumulator {subject_pred_masks[(subj, bone)][:, :, z].shape} "
                            f"for subject {subj}, bone {bone}, slice {z}"
                        )
                        raise ValueError(
                            f"Shape mismatch: pred_np {pred_np.shape} vs accumulator {subject_pred_masks[(subj, bone)][:, :, z].shape} "
                            f"for subject {subj}, bone {bone}, slice {z}"
                        )

                    subject_pred_masks[(subj, bone)][:, :, z] = pred_np.astype(np.uint8)

        # 6. Resample and save predictions for each mask
        for (subj, bone), pred_vol in subject_pred_masks.items():
            if subj in selected_subjects:
                subj_dir = out_dir / subj
                # Copy original GT mask
                orig_mask_path = subject_mask_paths.get(subj, {}).get(bone)
                if orig_mask_path is not None and os.path.exists(orig_mask_path):
                    shutil.copy(orig_mask_path, str(subj_dir / f"{bone}_mask.nii.gz"))
                    orig_mask_nii = nib.load(orig_mask_path)
                    orig_shape = orig_mask_nii.shape
                    orig_affine = orig_mask_nii.affine
                else:
                    self.logger.warning(f"Original mask not found for subject {subj}, bone {bone}, skipping copy.")
                    orig_shape = pred_vol.shape
                    orig_affine = np.eye(4)
                # Resample prediction to original shape (nearest)
                pred_resampled = scipy.ndimage.zoom(
                    pred_vol,
                    [orig_shape[0]/pred_vol.shape[0],
                    orig_shape[1]/pred_vol.shape[1],
                    orig_shape[2]/pred_vol.shape[2]],
                    order=0
                )
                # Save prediction mask
                self.logger.info(f"Prediction mask for subject {subj}, bone {bone}, nonzero={(pred_resampled > 0).sum()}")
                self.logger.info(f"GT Mask for subject {subj}, bone {bone}, nonzero={(orig_mask_nii.get_fdata() > 0).sum()}")
                
                nib.save(nib.Nifti1Image(pred_resampled, orig_affine), str(subj_dir / f"{bone}_pred_mask.nii.gz"))
    
    def _log_epoch_metrics(self, metrics: Dict[str, float]):
        """Log metrics with retry and batching."""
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
            # Save to local file as backup
            metrics_file = self.checkpoint_dir / f"metrics_epoch_{self.current_epoch}.json"
            import json
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f)

    def _log_step_metrics(self, step: int, losses: dict, scores: dict):
        """Log lightweight metrics to MLflow every n steps."""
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
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        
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
        torch.save(chk, path)
    
    def load_checkpoint(self, checkpoint_path: str):
        chk = torch.load(checkpoint_path, map_location=self.device)
        model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_load.load_state_dict(chk['model_state_dict'])
        self.optimizer.load_state_dict(chk['optimizer_state_dict'])
        self.scheduler.load_state_dict(chk['scheduler_state_dict'])
        self.current_epoch = chk['epoch'] + 1
        self.global_step = chk['global_step']
        self.best_metric = chk['best_metric']
        if self.use_amp and self.scaler and 'scaler_state_dict' in chk:
            self.scaler.load_state_dict(chk['scaler_state_dict'])
        self.logger.info(f"Resumed from checkpoint {checkpoint_path} at epoch {self.current_epoch}")


    def train(self, num_epochs: int):
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        try:
            for epoch in range(num_epochs):
                self.current_epoch = epoch
                self.logger.info(f"{'='*20} Start Epoch {epoch}/{num_epochs-1} {'='*20} ")
                
                if epoch == self.config['training'].get('warmup_epochs', 0):
                    self.logger.info(f"Warmup epochs completed, switching to full training mode.")
                    
                # set DDP seed
                if hasattr(self.train_dataloader, 'sampler') and hasattr(self.train_dataloader.sampler, 'set_epoch'):
                    self.train_dataloader.sampler.set_epoch(epoch)
                
                train_m = self.train_epoch()
                val_m   = self.validate_epoch()

                all_m   = {**train_m, **val_m}
                                 
                if self.global_rank == 0:
                    mon     = self.config['training'].get('monitor_metric', 'val_dice_score')
                    mode    = self.config['training'].get('monitor_mode', 'max')
                    cur     = val_m.get(mon, float('-inf') if mode=='max' else float('inf'))
                    improved = (cur > self.best_metric) if mode=='max' else (cur < self.best_metric)
                    self._log_epoch_metrics(all_m)

                    if (improved and self.current_epoch % self.config['training'].get('checkpoint_n_epochs',5) == 0) or (self.current_epoch == num_epochs - 1):
                        self.logger.info(f"🥇 New best {mon}: {cur:.4f} (prev: {self.best_metric:.4f})")
                        self.best_metric = cur
                        self.best_epoch = epoch
                        self.save_checkpoint(epoch, all_m)
                        self.save_predictions(epoch)
                        self.logger.info(f"💾 Checkpoint and predictions saved for new best model.")
                    elif not improved and self.current_epoch % self.config['training'].get('checkpoint_n_epochs',5) == 0:
                        self.logger.info(f"⏳ No improvement in {mon}: {cur:.4f} (best: {self.best_metric:.4f})")
            
                if self.world_size > 1:
                    dist.barrier()
        

            self.logger.info(f"🏁 Training completed. Best {self.config['training'].get('monitor_metric', 'val_dice_score')}: {self.best_metric:.4f} at epoch {self.best_epoch} 🏁")

        except Exception as e:
            self.logger.error(f"Training failed at epoch {self.current_epoch}: {e}")
            raise
