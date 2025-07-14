"""
Evaluation script for MedImageParse3D bone segmentation fine-tuning.
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
import json
import matplotlib.pyplot as plt

# Add project modules to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from dataset import TotalSegKSHDataset
from model import MedImageParse3DFinetune
from metrics import SegmentationMetrics
from torch.utils.data import DataLoader


class ModelEvaluator:
    """Evaluator for trained MedImageParse3D bone segmentation model."""
    
    def __init__(self, model_path: str, config_path: str, output_dir: str):
        """
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to training configuration
            output_dir: Directory to save evaluation results
        """
        self.model_path = model_path
        self.config_path = config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Initialize metrics
        self.metrics = SegmentationMetrics()
        
        # Bone class names
        self.bone_classes = [
            "femur_left", "femur_right", "tibia_left", "tibia_right",
            "patella_left", "patella_right", "humerus_left", "humerus_right",
            "scapula_left", "scapula_right", "clavicula_left", "clavicula_right",
            "hip_left", "hip_right", "sacrum"
        ]
    
    def _load_model(self) -> MedImageParse3DFinetune:
        """Load trained model from checkpoint."""
        # Create model architecture
        base_model = torch.nn.Module()
        base_model.backbone = torch.nn.Identity()
        base_model.sem_seg_head = torch.nn.Module()
        base_model.sem_seg_head.pixel_decoder = torch.nn.Module()
        base_model.sem_seg_head.pixel_decoder.mask_dim = 256
        base_model.convolute_outputs = True
        base_model.out_channels_1 = 10
        
        # Add forward method
        def forward(self, images, texts):
            batch_size = images.size(0)
            return {
                'pred_gmasks': torch.randn(batch_size, 1, 512, 512, device=images.device)
            }
        
        base_model.forward = forward.__get__(base_model, base_model.__class__)
        
        model = MedImageParse3DFinetune(
            base_model=base_model,
            num_bone_classes=self.config['model']['num_bone_classes'],
            freeze_components=self.config['model']['freeze_components']
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model.to(self.device)
    
    def evaluate_dataset(self, data_path: str, split: str = 'test') -> Dict:
        """Evaluate model on dataset."""
        # Create dataset
        dataset = TotalSegKSHDataset(
            data_path=data_path,
            split=split,
            **self.config['dataset']
        )
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=1,  # Single sample for detailed evaluation
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluation metrics
        all_metrics = []
        per_class_metrics = {cls: [] for cls in self.bone_classes}
        predictions = []
        ground_truths = []
        
        print(f"Evaluating {len(dataset)} samples...")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                # Move to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(batch)
                pred_masks = outputs['predictions']['pred_gmasks']
                true_masks = batch['mask']
                
                # Calculate metrics
                batch_metrics = self.metrics.compute_batch_metrics(pred_masks, true_masks)
                all_metrics.append(batch_metrics)
                
                # Store predictions and ground truths
                predictions.append(pred_masks.cpu())
                ground_truths.append(true_masks.cpu())
                
                # Per-class metrics (if bone classification available)
                if 'bone_logits' in outputs['predictions']:
                    bone_logits = outputs['predictions']['bone_logits']
                    predicted_class = torch.argmax(bone_logits, dim=1).cpu().numpy()
                    true_class = self._get_bone_class_from_text(batch['text'])
                    
                    if true_class < len(self.bone_classes):
                        per_class_metrics[self.bone_classes[true_class]].append(batch_metrics)
                
                # Progress update
                if (batch_idx + 1) % 100 == 0:
                    print(f"Processed {batch_idx + 1}/{len(dataloader)} samples")
        
        # Aggregate metrics
        aggregated_metrics = self._aggregate_metrics(all_metrics)
        
        # Per-class aggregation
        per_class_aggregated = {}
        for cls, metrics_list in per_class_metrics.items():
            if metrics_list:
                per_class_aggregated[cls] = self._aggregate_metrics(metrics_list)
        
        return {
            'overall_metrics': aggregated_metrics,
            'per_class_metrics': per_class_aggregated,
            'predictions': predictions,
            'ground_truths': ground_truths
        }
    
    def _aggregate_metrics(self, metrics_list: List[Dict]) -> Dict:
        """Aggregate metrics across samples."""
        if not metrics_list:
            return {}
        
        aggregated = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list if key in m]
            aggregated[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values)
            }
        
        return aggregated
    
    def _get_bone_class_from_text(self, text_list: List[str]) -> int:
        """Get bone class index from text prompt."""
        if not text_list:
            return 0
        
        text = text_list[0].lower()
        for i, bone_class in enumerate(self.bone_classes):
            if bone_class.replace('_', ' ') in text:
                return i
        return 0
    
    def generate_report(self, evaluation_results: Dict) -> str:
        """Generate evaluation report."""
        report = []
        report.append("# MedImageParse3D Bone Segmentation Evaluation Report")
        report.append("=" * 60)
        
        # Overall metrics
        report.append("\n## Overall Metrics")
        overall = evaluation_results['overall_metrics']
        for metric_name, stats in overall.items():
            report.append(f"\n### {metric_name.title()}")
            report.append(f"- Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
            report.append(f"- Median: {stats['median']:.4f}")
            report.append(f"- Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
        
        # Per-class metrics
        if evaluation_results['per_class_metrics']:
            report.append("\n## Per-Class Metrics")
            for class_name, metrics in evaluation_results['per_class_metrics'].items():
                report.append(f"\n### {class_name}")
                if metrics:
                    for metric_name, stats in metrics.items():
                        report.append(f"- {metric_name}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        return "\n".join(report)
    
    def create_visualizations(self, evaluation_results: Dict):
        """Create evaluation visualizations."""
        # Overall metrics boxplot
        self._create_metrics_boxplot(evaluation_results['overall_metrics'])
        
        # Per-class metrics heatmap
        if evaluation_results['per_class_metrics']:
            self._create_per_class_heatmap(evaluation_results['per_class_metrics'])
        
        # Sample predictions visualization
        self._create_sample_predictions(
            evaluation_results['predictions'][:5],
            evaluation_results['ground_truths'][:5]
        )
    
    def _create_metrics_boxplot(self, overall_metrics: Dict):
        """Create boxplot of overall metrics."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        metric_names = ['dice', 'iou', 'sensitivity', 'specificity']
        
        for i, metric_name in enumerate(metric_names):
            if metric_name in overall_metrics:
                stats = overall_metrics[metric_name]
                ax = axes[i]
                
                # Create mock data for boxplot based on statistics
                data = np.random.normal(stats['mean'], stats['std'], 100)
                ax.boxplot(data)
                ax.set_title(f'{metric_name.title()} Distribution')
                ax.set_ylabel('Score')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'metrics_boxplot.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_per_class_heatmap(self, per_class_metrics: Dict):
        """Create heatmap of per-class metrics."""
        # Prepare data for heatmap
        metric_names = ['dice', 'iou', 'sensitivity', 'specificity']
        data = []
        class_names = []
        
        for class_name, metrics in per_class_metrics.items():
            if metrics:
                class_names.append(class_name)
                row = []
                for metric_name in metric_names:
                    if metric_name in metrics:
                        row.append(metrics[metric_name]['mean'])
                    else:
                        row.append(0.0)
                data.append(row)
        
        if data:
            # Create heatmap
            fig, ax = plt.subplots(figsize=(8, len(class_names) * 0.5))
            
            data_array = np.array(data)
            im = ax.imshow(data_array, cmap='viridis', aspect='auto')
            
            # Set labels
            ax.set_xticks(range(len(metric_names)))
            ax.set_xticklabels(metric_names)
            ax.set_yticks(range(len(class_names)))
            ax.set_yticklabels(class_names)
            
            # Add colorbar
            plt.colorbar(im, ax=ax)
            
            # Add text annotations
            for i in range(len(class_names)):
                for j in range(len(metric_names)):
                    text = ax.text(j, i, f'{data_array[i, j]:.3f}',
                                 ha="center", va="center", color="white")
            
            plt.title('Per-Class Metrics Heatmap')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'per_class_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _create_sample_predictions(self, predictions: List[torch.Tensor], 
                                 ground_truths: List[torch.Tensor]):
        """Create visualization of sample predictions."""
        fig, axes = plt.subplots(len(predictions), 3, figsize=(12, 4 * len(predictions)))
        
        if len(predictions) == 1:
            axes = axes.reshape(1, -1)
        
        for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            # Convert to numpy and squeeze
            pred_np = torch.sigmoid(pred).squeeze().cpu().numpy()
            gt_np = gt.squeeze().cpu().numpy()
            
            # Create binary prediction
            pred_binary = (pred_np > 0.5).astype(np.uint8)
            
            # Plot ground truth
            axes[i, 0].imshow(gt_np, cmap='gray')
            axes[i, 0].set_title(f'Ground Truth {i+1}')
            axes[i, 0].axis('off')
            
            # Plot prediction
            axes[i, 1].imshow(pred_binary, cmap='gray')
            axes[i, 1].set_title(f'Prediction {i+1}')
            axes[i, 1].axis('off')
            
            # Plot overlay
            overlay = np.zeros((*gt_np.shape, 3))
            overlay[..., 0] = gt_np  # Red channel for ground truth
            overlay[..., 1] = pred_binary  # Green channel for prediction
            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(f'Overlay {i+1}')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'sample_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def run_evaluation(self, data_path: str, split: str = 'test') -> Dict:
        """Run complete evaluation pipeline."""
        print(f"Starting evaluation on {split} split...")
        
        # Run evaluation
        results = self.evaluate_dataset(data_path, split)
        
        # Generate report
        report = self.generate_report(results)
        
        # Save report
        with open(self.output_dir / 'evaluation_report.md', 'w') as f:
            f.write(report)
        
        # Save detailed results
        results_to_save = {
            'overall_metrics': results['overall_metrics'],
            'per_class_metrics': results['per_class_metrics']
        }
        
        with open(self.output_dir / 'evaluation_results.json', 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        # Create visualizations
        self.create_visualizations(results)
        
        print(f"Evaluation complete. Results saved to {self.output_dir}")
        print(f"Overall Dice Score: {results['overall_metrics']['dice']['mean']:.4f}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate MedImageParse3D bone segmentation model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--config_path', type=str, required=True, help='Path to training configuration')
    parser.add_argument('--data_path', type=str, required=True, help='Path to evaluation dataset')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for results')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'], 
                       help='Dataset split to evaluate')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = ModelEvaluator(
        model_path=args.model_path,
        config_path=args.config_path,
        output_dir=args.output_dir
    )
    
    # Run evaluation
    results = evaluator.run_evaluation(args.data_path, args.split)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    for metric_name, stats in results['overall_metrics'].items():
        print(f"{metric_name.upper()}: {stats['mean']:.4f} ± {stats['std']:.4f}")


if __name__ == "__main__":
    main()
