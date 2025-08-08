"""
Evaluation metrics for MedImageParse3D bone segmentation.
"""

import torch
import torch.nn.functional as F 
import numpy as np
from typing import Dict, List
from scipy.spatial.distance import directed_hausdorff


class SegmentationMetrics:
    """Segmentation metrics for evaluation."""
    
    def __init__(self, smooth: float = 1e-7, metric_list: List[str] = None, threshold: float = .5 ):
        self.smooth = smooth
        self.metric_list = metric_list
        self.threshold = threshold
    
    def dice_coefficient(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Dice coefficient."""
        # Handle resolution mismatch
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(0) if pred.dim() == 3 else pred,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            if pred.dim() == 4 and pred.size(0) == 1:
                pred = pred.squeeze(0)
        
        pred = torch.sigmoid(pred) > self.threshold
        target = target > self.threshold
        
        intersection = (pred & target).float().sum()
        union = pred.float().sum() + target.float().sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return dice
    
    def iou_score(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate IoU (Intersection over Union)."""
        # Handle resolution mismatch
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(0) if pred.dim() == 3 else pred,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            if pred.dim() == 4 and pred.size(0) == 1:
                pred = pred.squeeze(0)
        
        pred = torch.sigmoid(pred) > self.threshold
        target = target > self.threshold
        
        intersection = (pred & target).float().sum()
        union = (pred | target).float().sum()
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return iou
    
    def sensitivity(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate sensitivity (recall)."""
        # Handle resolution mismatch
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(0) if pred.dim() == 3 else pred,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            if pred.dim() == 4 and pred.size(0) == 1:
                pred = pred.squeeze(0)
        
        pred = torch.sigmoid(pred) > self.threshold
        target = target > self.threshold
        
        tp = (pred & target).float().sum()
        fn = (target & ~pred).float().sum()
        
        sensitivity = (tp + self.smooth) / (tp + fn + self.smooth)
        return sensitivity
    
    def specificity(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate specificity."""
        # Handle resolution mismatch
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(0) if pred.dim() == 3 else pred,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            if pred.dim() == 4 and pred.size(0) == 1:
                pred = pred.squeeze(0)
        
        pred = torch.sigmoid(pred) > self.threshold
        target = target > self.threshold
        
        tn = (~pred & ~target).float().sum()
        fp = (pred & ~target).float().sum()
        
        specificity = (tn + self.smooth) / (tn + fp + self.smooth)
        return specificity
    
    def hausdorff_distance(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calculate Hausdorff distance."""
        # Handle resolution mismatch
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred.unsqueeze(0) if pred.dim() == 3 else pred,
                size=target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            if pred.dim() == 4 and pred.size(0) == 1:
                pred = pred.squeeze(0)
        
        pred_np = (torch.sigmoid(pred) > self.threshold).cpu().numpy()
        target_np = (target > self.threshold).cpu().numpy()
        
        # Find contour points
        pred_points = np.argwhere(pred_np)
        target_points = np.argwhere(target_np)
        
        if len(pred_points) == 0 or len(target_points) == 0:
            return float('inf')
        
        # Calculate bidirectional Hausdorff distance
        hd1 = directed_hausdorff(pred_points, target_points)[0]
        hd2 = directed_hausdorff(target_points, pred_points)[0]
        
        return max(hd1, hd2)
    
    def compute_batch_metrics(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Compute metrics for a batch."""
        batch_size = predictions.size(0)
        
        if self.metric_list is None:            
            metrics = {
                'dice': 0.0,
                'iou': 0.0,
                'sensitivity': 0.0,
                'specificity': 0.0,
                'hausdorff_distance': 0.0
            }
        else:
            metrics = {metric: 0.0 for metric in self.metric_list}
        
        for i in range(batch_size):
            pred = predictions[i]
            target = targets[i]
            
            if 'dice' in self.metric_list:
                metrics['dice'] += self.dice_coefficient(pred, target).item()
            if 'iou' in self.metric_list:
                metrics['iou'] += self.iou_score(pred, target).item()
            if 'sensitivity' in self.metric_list:
                metrics['sensitivity'] += self.sensitivity(pred, target).item()
            if 'specificity' in self.metric_list:
                metrics['specificity'] += self.specificity(pred, target).item()
            if 'hausdorff_distance' in self.metric_list:
                metrics['hausdorff_distance'] += self.hausdorff_distance(pred, target).item()
        
        # Average metrics over batch
        for key in metrics:
            metrics[key] /= batch_size

        return metrics
    
    def compute_class_metrics(self, predictions: List[torch.Tensor], targets: List[torch.Tensor], 
                            class_names: List[str]) -> Dict[str, Dict[str, float]]:
        """Compute metrics per class."""
        class_metrics = {}
        
        for i, class_name in enumerate(class_names):
            class_preds = [pred[i] for pred in predictions]
            class_targets = [target[i] for target in targets]
            
            class_metrics[class_name] = self.compute_batch_metrics(
                torch.stack(class_preds),
                torch.stack(class_targets)
            )
        
        return class_metrics
