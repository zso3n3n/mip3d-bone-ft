"""
Loss functions for fine-tuning MedImageParse3D bone segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
import re


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted masks (B, 1, H, W)
            target: Ground truth masks (B, 1, H, W)
        """
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        
        # Compute Dice coefficient
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth
        )
        
        # Return Dice loss
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted logits (B, 1, H, W)
            target: Ground truth masks (B, 1, H, W)
        """
        # Convert to probabilities
        pred_prob = torch.sigmoid(pred)
        
        # Compute focal loss
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.where(target == 1, pred_prob, 1 - pred_prob)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    """Tversky loss for handling class imbalance in segmentation."""
    
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha  # Weight for false positives
        self.beta = beta    # Weight for false negatives
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted masks (B, 1, H, W)
            target: Ground truth masks (B, 1, H, W)
        """
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        
        # True positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum(dim=1)
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)
        
        # Tversky index
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1.0 - tversky.mean()


class ComboLoss(nn.Module):
    """Combination of multiple loss functions."""
    
    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.3,
        tversky_weight: float = 0.2,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.tversky_loss = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: Predicted masks (B, 1, H, W)
            target: Ground truth masks (B, 1, H, W)
        """
        dice_loss = self.dice_loss(pred, target)
        focal_loss = self.focal_loss(pred, target)
        tversky_loss = self.tversky_loss(pred, target)
        
        total_loss = (
            self.dice_weight * dice_loss +
            self.focal_weight * focal_loss +
            self.tversky_weight * tversky_loss
        )
        
        return {
            'dice_loss': dice_loss,
            'focal_loss': focal_loss,
            'tversky_loss': tversky_loss,
            'total_loss': total_loss
        }


class SegmentationLoss(nn.Module):
    """Main loss function for MedImageParse3D fine-tuning."""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        
        # Segmentation loss
        if config['segmentation']['type'] == 'combo':
            self.seg_loss = ComboLoss(
                dice_weight=config['segmentation']['dice_weight'],
                focal_weight=config['segmentation']['focal_weight'],
                tversky_weight=config['segmentation']['tversky_weight'],
                focal_alpha=config['segmentation']['focal_alpha'],
                focal_gamma=config['segmentation']['focal_gamma'],
                tversky_alpha=config['segmentation']['tversky_alpha'],
                tversky_beta=config['segmentation']['tversky_beta']
            )
        elif config['segmentation']['type'] == 'dice':
            self.seg_loss = DiceLoss()
        elif config['segmentation']['type'] == 'focal':
            self.seg_loss = FocalLoss(
                alpha=config['segmentation']['focal_alpha'],
                gamma=config['segmentation']['focal_gamma']
            )
        else:
            raise ValueError(f"Unknown segmentation loss: {config['segmentation']['type']}")
        
        # Object existence loss
        self.object_existence_loss = nn.BCELoss()
        
        # Bone classification loss (if used)
        self.bone_classification_loss = nn.CrossEntropyLoss()
        
        # Loss weights
        self.seg_weight = config['weights']['segmentation']
        self.existence_weight = config['weights']['object_existence']
        self.classification_weight = config['weights'].get('bone_classification', 0.0)
        
        # Bone class mapping for text prompts
        self.bone_class_map = {
            'femur_left': 0, 'femur_right': 1, 'hip_left': 2, 'hip_right': 3,
            'sacrum': 4, 'humerus_left': 5, 'humerus_right': 6, 'scapula_left': 7,
            'scapula_right': 8, 'clavicula_left': 9, 'clavicula_right': 10,
            'patella_left': 11, 'patella_right': 12, 'tibia_left': 13, 'tibia_right': 14,
            'fibula_left': 15, 'fibula_right': 16
        }
    
    def forward(self, outputs: Dict, targets: Dict) -> Dict[str, torch.Tensor]:
        """
        Compute total loss for training.
        
        Args:
            outputs: Model outputs dictionary
            targets: Target dictionary containing masks and metadata
        """
        predictions = outputs['predictions']
        
        # Segmentation loss
        pred_masks = predictions['pred_gmasks']
        gt_masks = targets['mask']
        
        if isinstance(self.seg_loss, ComboLoss):
            seg_loss_dict = self.seg_loss(pred_masks, gt_masks)
            seg_loss = seg_loss_dict['total_loss']
        else:
            seg_loss = self.seg_loss(pred_masks, gt_masks)
            seg_loss_dict = {'segmentation_loss': seg_loss}
        
        # Object existence loss
        pred_existence = predictions['object_existence']
        
        # Generate object existence targets based on mask content
        gt_existence = (gt_masks.sum(dim=[1, 2, 3]) > 0).float()
        existence_loss = self.object_existence_loss(pred_existence, gt_existence)
        
        # Bone classification loss (if applicable)
        classification_loss = torch.tensor(0.0, device=pred_masks.device)
        if self.classification_weight > 0 and predictions.get('bone_logits') is not None:
            # Extract bone class from text prompts
            text_prompts = targets['text']
            class_targets = []
            
            for prompt in text_prompts:
                # Extract bone name from prompt (format: "segment the {bone_name}")
                bone_name = self._extract_bone_name(prompt)
                class_id = self.bone_class_map.get(bone_name, 0)  # Default to 0 if not found
                class_targets.append(class_id)
            
            class_targets = torch.tensor(class_targets, device=pred_masks.device)
            bone_logits = predictions['bone_logits']
            classification_loss = self.bone_classification_loss(bone_logits, class_targets)
        
        # Total loss
        total_loss = (
            self.seg_weight * seg_loss +
            self.existence_weight * existence_loss +
            self.classification_weight * classification_loss
        )
        
        loss_dict = {
            'total_loss': total_loss,
            'segmentation_loss': seg_loss,
            'object_existence_loss': existence_loss,
            'bone_classification_loss': classification_loss
        }
        
        # Add individual segmentation losses if using combo loss
        if isinstance(self.seg_loss, ComboLoss):
            for key, value in seg_loss_dict.items():
                if key != 'total_loss':
                    loss_dict[f"seg_{key}"] = value
        
        return loss_dict

    def _extract_bone_name(self, prompt: str) -> str:
        """
        Extract bone name from text prompt.
        
        Args:
            prompt: Text prompt (e.g., "segment the femur_left")
            
        Returns:
            Bone name (e.g., "femur_left")
        """
        # Remove common prefixes and suffixes
        prompt = prompt.lower().strip()
        
        # Handle different prompt formats
        if "segment the " in prompt:
            bone_name = prompt.replace("segment the ", "")
        elif "segment " in prompt:
            bone_name = prompt.replace("segment ", "")
        elif "find the " in prompt:
            bone_name = prompt.replace("find the ", "")
        elif "detect " in prompt:
            bone_name = prompt.replace("detect ", "")
        else:
            # Fallback: assume the last word is the bone name
            bone_name = prompt.split()[-1]
        
        # Clean up the bone name
        bone_name = bone_name.strip().replace(" ", "_")
        
        return bone_name


class ValidationLoss(nn.Module):
    """Simplified loss for validation (without training-specific components)."""
    
    def __init__(self):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCELoss()
    
    def forward(self, outputs: Dict, targets: Dict) -> Dict[str, torch.Tensor]:
        """Compute validation losses."""
        predictions = outputs['predictions']
        
        # Segmentation loss
        pred_masks = predictions['pred_gmasks']
        gt_masks = targets['mask']
        dice_loss = self.dice_loss(pred_masks, gt_masks)
        
        # Object existence loss
        pred_existence = predictions['object_existence']
        gt_existence = (gt_masks.sum(dim=[1, 2, 3]) > 0).float()
        existence_loss = self.bce_loss(pred_existence, gt_existence)
        
        return {
            'dice_loss': dice_loss,
            'existence_loss': existence_loss,
            'total_loss': dice_loss + existence_loss
        }
