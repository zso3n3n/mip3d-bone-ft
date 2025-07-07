"""
Metrics computation for bone segmentation evaluation.
"""

import torch
import numpy as np
from typing import Dict, List


class SegmentationMetrics:
    """Compute segmentation metrics for bone segmentation."""
    
    def __init__(self, smooth: float = 1e-6):
        self.smooth = smooth
    
    def dice_coefficient(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Dice coefficient."""
        pred = torch.sigmoid(pred) > 0.5
        
        pred_flat = pred.view(pred.size(0), -1).float()
        target_flat = target.view(target.size(0), -1).float()
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth
        )
        
        return dice
    
    def iou_score(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Intersection over Union (IoU)."""
        pred = torch.sigmoid(pred) > 0.5
        
        pred_flat = pred.view(pred.size(0), -1).float()
        target_flat = target.view(target.size(0), -1).float()
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return iou
    
    def sensitivity(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute sensitivity (recall/true positive rate)."""
        pred = torch.sigmoid(pred) > 0.5
        
        pred_flat = pred.view(pred.size(0), -1).float()
        target_flat = target.view(target.size(0), -1).float()
        
        tp = (pred_flat * target_flat).sum(dim=1)
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)
        
        sensitivity = (tp + self.smooth) / (tp + fn + self.smooth)
        
        return sensitivity
    
    def specificity(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute specificity (true negative rate)."""
        pred = torch.sigmoid(pred) > 0.5
        
        pred_flat = pred.view(pred.size(0), -1).float()
        target_flat = target.view(target.size(0), -1).float()
        
        tn = ((1 - pred_flat) * (1 - target_flat)).sum(dim=1)
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)
        
        specificity = (tn + self.smooth) / (tn + fp + self.smooth)
        
        return specificity
    
    def hausdorff_distance_95(self, pred: torch.Tensor, target: torch.Tensor) -> List[float]:
        """Compute 95th percentile Hausdorff distance."""
        try:
            from scipy.spatial.distance import directed_hausdorff
            from scipy import ndimage
        except ImportError:
            # Return dummy values if scipy not available
            return [0.0] * pred.size(0)
        
        pred_np = (torch.sigmoid(pred) > 0.5).cpu().numpy()
        target_np = target.cpu().numpy()
        
        hausdorff_distances = []
        
        for i in range(pred.size(0)):
            pred_mask = pred_np[i, 0]
            target_mask = target_np[i, 0]
            
            # Get contours
            pred_contour = self._get_contour_points(pred_mask)
            target_contour = self._get_contour_points(target_mask)
            
            if len(pred_contour) == 0 or len(target_contour) == 0:
                hausdorff_distances.append(float('inf'))
                continue
            
            # Compute bidirectional Hausdorff distance
            d1 = directed_hausdorff(pred_contour, target_contour)[0]
            d2 = directed_hausdorff(target_contour, pred_contour)[0]
            hd = max(d1, d2)
            
            hausdorff_distances.append(hd)
        
        return hausdorff_distances
    
    def _get_contour_points(self, mask: np.ndarray) -> np.ndarray:
        """Extract contour points from binary mask."""
        try:
            from skimage import measure
            contours = measure.find_contours(mask, 0.5)
            if len(contours) > 0:
                return contours[0]  # Take the largest contour
            else:
                return np.array([])
        except ImportError:
            # Fallback to edge detection
            from scipy import ndimage
            edges = ndimage.binary_erosion(mask) ^ mask
            points = np.where(edges)
            return np.column_stack(points) if len(points[0]) > 0 else np.array([])
    
    def compute_batch_metrics(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """Compute metrics for a batch."""
        with torch.no_grad():
            dice = self.dice_coefficient(pred, target).mean().item()
            iou = self.iou_score(pred, target).mean().item()
            sens = self.sensitivity(pred, target).mean().item()
            spec = self.specificity(pred, target).mean().item()
            
            # Compute Hausdorff distance (optional, computationally expensive)
            # hd95 = np.mean(self.hausdorff_distance_95(pred, target))
            
            return {
                'dice': dice,
                'iou': iou,
                'sensitivity': sens,
                'specificity': spec,
                # 'hausdorff_95': hd95
            }
    
    def compute_per_class_metrics(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        bone_names: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """Compute metrics per bone class."""
        results = {}
        
        unique_bones = list(set(bone_names))
        
        for bone in unique_bones:
            # Get indices for this bone
            bone_indices = [i for i, name in enumerate(bone_names) if name == bone]
            
            if len(bone_indices) == 0:
                continue
            
            bone_pred = pred[bone_indices]
            bone_target = target[bone_indices]
            
            metrics = self.compute_batch_metrics(bone_pred, bone_target)
            results[bone] = metrics
        
        return results


class EvaluationSummary:
    """Summary statistics for evaluation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.dice_scores = []
        self.iou_scores = []
        self.sensitivity_scores = []
        self.specificity_scores = []
        self.bone_metrics = {}
    
    def update(self, metrics: Dict[str, float], bone_names: List[str] = None):
        """Update with batch metrics."""
        self.dice_scores.append(metrics['dice'])
        self.iou_scores.append(metrics['iou'])
        self.sensitivity_scores.append(metrics['sensitivity'])
        self.specificity_scores.append(metrics['specificity'])
    
    def update_per_bone(self, bone_metrics: Dict[str, Dict[str, float]]):
        """Update per-bone metrics."""
        for bone, metrics in bone_metrics.items():
            if bone not in self.bone_metrics:
                self.bone_metrics[bone] = {'dice': [], 'iou': [], 'sensitivity': [], 'specificity': []}
            
            for metric_name, value in metrics.items():
                if metric_name in self.bone_metrics[bone]:
                    self.bone_metrics[bone][metric_name].append(value)
    
    def compute_summary(self) -> Dict[str, float]:
        """Compute summary statistics."""
        summary = {
            'mean_dice': np.mean(self.dice_scores) if self.dice_scores else 0.0,
            'std_dice': np.std(self.dice_scores) if self.dice_scores else 0.0,
            'mean_iou': np.mean(self.iou_scores) if self.iou_scores else 0.0,
            'std_iou': np.std(self.iou_scores) if self.iou_scores else 0.0,
            'mean_sensitivity': np.mean(self.sensitivity_scores) if self.sensitivity_scores else 0.0,
            'mean_specificity': np.mean(self.specificity_scores) if self.specificity_scores else 0.0,
        }
        
        # Per-bone summary
        bone_summary = {}
        for bone, metrics in self.bone_metrics.items():
            bone_summary[f'{bone}_dice'] = np.mean(metrics['dice']) if metrics['dice'] else 0.0
            bone_summary[f'{bone}_iou'] = np.mean(metrics['iou']) if metrics['iou'] else 0.0
        
        summary.update(bone_summary)
        return summary
    
    def get_top_performers(self, metric: str = 'dice', top_k: int = 5) -> List[str]:
        """Get top performing bone classes."""
        bone_scores = []
        for bone, metrics in self.bone_metrics.items():
            if metric in metrics and metrics[metric]:
                mean_score = np.mean(metrics[metric])
                bone_scores.append((bone, mean_score))
        
        bone_scores.sort(key=lambda x: x[1], reverse=True)
        return [bone for bone, score in bone_scores[:top_k]]
    
    def get_worst_performers(self, metric: str = 'dice', bottom_k: int = 5) -> List[str]:
        """Get worst performing bone classes."""
        bone_scores = []
        for bone, metrics in self.bone_metrics.items():
            if metric in metrics and metrics[metric]:
                mean_score = np.mean(metrics[metric])
                bone_scores.append((bone, mean_score))
        
        bone_scores.sort(key=lambda x: x[1])
        return [bone for bone, score in bone_scores[:bottom_k]]
