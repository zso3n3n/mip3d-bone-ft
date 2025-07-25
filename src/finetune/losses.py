"""
Loss functions for MedImageParse3D bone segmentation fine-tuning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""
    
    def __init__(self, smooth: float = 1.0, include_background: bool = False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [B, C, H, W] or [B, 1, H, W]
            targets: [B, 1, H, W] or [B, H, W]
        """
        if predictions.dim() == 4 and predictions.size(1) > 1:
            predictions = torch.softmax(predictions, dim=1)
        else:
            predictions = torch.sigmoid(predictions)
        
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        
        # Flatten tensors
        predictions = predictions.view(predictions.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        
        # Calculate intersection and union
        intersection = (predictions * targets).sum(dim=1)
        union = predictions.sum(dim=1) + targets.sum(dim=1)
        
        # Calculate dice coefficient
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Return negative dice as loss
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Focal loss for addressing class imbalance."""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [B, C, H, W] or [B, 1, H, W]
            targets: [B, 1, H, W] or [B, H, W]
        """
        if predictions.dim() == 4 and predictions.size(1) > 1:
            ce_loss = F.cross_entropy(predictions, targets.squeeze(1).long(), reduction='none')
            pt = torch.exp(-ce_loss)
        else:
            # Remove sigmoid and use binary_cross_entropy_with_logits for autocast safety
            if targets.dim() == 3:
                targets = targets.unsqueeze(1)
            
            ce_loss = F.binary_cross_entropy_with_logits(predictions, targets, reduction='none')
            pt = torch.exp(-ce_loss)
        
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    """Tversky loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [B, C, H, W] or [B, 1, H, W]
            targets: [B, 1, H, W] or [B, H, W]
        """
        if predictions.dim() == 4 and predictions.size(1) > 1:
            predictions = torch.softmax(predictions, dim=1)
        else:
            predictions = torch.sigmoid(predictions)
        
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        
        # Flatten tensors
        predictions = predictions.view(predictions.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        
        # Calculate true positives, false positives, and false negatives
        tp = (predictions * targets).sum(dim=1)
        fp = ((1 - targets) * predictions).sum(dim=1)
        fn = (targets * (1 - predictions)).sum(dim=1)
        
        # Calculate Tversky index
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        # Return negative Tversky as loss
        return 1.0 - tversky.mean()


class ComboLoss(nn.Module):
    """Combination of multiple loss functions."""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.weights = config['weights']
        self.metrics = config.get('metrics', ['dice', 'focal', 'tversky'])
        # Initialize individual loss functions
        self.dice_loss = DiceLoss(**config['dice'])
        self.focal_loss = FocalLoss(**config['focal'])
        self.tversky_loss = TverskyLoss(**config['tversky'])
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: [B, C, H, W] or [B, 1, H, W]
            targets: [B, 1, H, W] or [B, H, W]
        Returns:
            Dictionary with individual losses and total loss
        """
        # Ensure predictions and targets have matching spatial dimensions
        if predictions.shape[-2:] != targets.shape[-2:]:
            predictions = F.interpolate(
                predictions, 
                size=targets.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )

        losses = {}
        total_loss = 0.0
        if 'dice' in self.metrics:
            dice_loss = self.dice_loss(predictions, targets)
            losses['dice'] = dice_loss
            total_loss += self.weights.get('dice', 0.0) * dice_loss
        if 'focal' in self.metrics:
            focal_loss = self.focal_loss(predictions, targets)
            losses['focal'] = focal_loss
            total_loss += self.weights.get('focal', 0.0) * focal_loss
        if 'tversky' in self.metrics:
            tversky_loss = self.tversky_loss(predictions, targets)
            losses['tversky'] = tversky_loss
            total_loss += self.weights.get('tversky', 0.0) * tversky_loss
        losses['total'] = total_loss
        return losses


class SegmentationLoss(nn.Module):
    """Complete segmentation loss including auxiliary losses."""
    
    def __init__(self, config: Dict, pos_weight: float = 1.0):
        super().__init__()
        self.config = config
        # Main segmentation loss
        self.segmentation_loss = ComboLoss(config['segmentation_loss'])
        # Object existence loss with pos_weight for class imbalance
        self.object_existence_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        self.object_existence_weight = config.get('object_existence_weight', 0.1)
        # Bone classification loss
        self.bone_classification_loss = nn.CrossEntropyLoss(
            label_smoothing=config.get('bone_classification_loss_smoothing', 0.0)
        )
        self.bone_classification_weight = config.get('bone_classification_weight', 0.1)
    
    def forward(self, outputs: Dict, batch: Dict) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: Model outputs dictionary
            batch: Batch dictionary with ground truth
        
        Returns:
            Dictionary with all loss components
        """
        predictions = outputs['predictions']
        
        # Main segmentation loss
        seg_losses = self.segmentation_loss(
            predictions['pred_gmasks'],
            batch['mask']
        )
        
        # Object existence loss
        object_existence_loss = self.object_existence_loss(
            predictions['object_existence'],
            (batch['mask'].sum(dim=[1, 2, 3]) > 0).float().unsqueeze(1)  # Shappe: (4,1)
        )
        
        # Bone classification loss (if available)
        bone_classification_loss = torch.tensor(0.0, device=predictions['pred_gmasks'].device)
        if 'bone_logits' in predictions and predictions['bone_logits'] is not None:
            # Create bone class labels from text prompts
            bone_labels = self._create_bone_labels(batch['text'], predictions['pred_gmasks'].device)
            bone_classification_loss = self.bone_classification_loss(
                predictions['bone_logits'],
                bone_labels
            )
        
        # Total loss
        total_loss = (
            seg_losses['total'] +
            self.object_existence_weight * object_existence_loss +
            self.bone_classification_weight * bone_classification_loss
        )
        
        out = {
            'total': total_loss,
            'segmentation': seg_losses['total'],
            'object_existence': object_existence_loss,
            'bone_classification': bone_classification_loss
        }
        for k in ['dice', 'focal', 'tversky']:
            if k in seg_losses:
                out[k] = seg_losses[k]
        return out
    
    def _create_bone_labels(self, text_prompts: List[str], device: torch.device) -> torch.Tensor:
        """Create bone class labels from text prompts."""
        bone_classes = {
            "femur left": 0, "femur right": 1, "tibia left": 2, "tibia right": 3,
            "patella left": 4, "patella right": 5, "humerus left": 6, "humerus right": 7,
            "scapula left": 8, "scapula right": 9, "clavicula left": 10, "clavicula right": 11,
            "hip left": 12, "hip right": 13, "sacrum": 14
        }
        
        labels = []
        for text in text_prompts:
            label = bone_classes.get(text.lower(), 0)  # Default to 0 if not found
            labels.append(label)
        
        return torch.tensor(labels, device=device, dtype=torch.long)
