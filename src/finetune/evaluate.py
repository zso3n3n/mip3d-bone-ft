"""
Evaluation script for the fine-tuned bone segmentation model.
"""

import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import TotalSegKSHDataset, collate_fn
from metrics import SegmentationMetrics, EvaluationSummary
from torch.utils.data import DataLoader


def evaluate_model(model_path: str, dataset_path: str, output_dir: str):
    """Evaluate the fine-tuned model on test data."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint.get('config', {})
    
    # Create model (assuming we have the architecture)
    # This would need the actual model loading logic
    model = None  # Placeholder - would load actual model here
    
    # Create test dataset
    print("Loading test dataset...")
    test_dataset = TotalSegKSHDataset(
        data_path=dataset_path,
        image_size=512,
        slice_sampling="center",
        num_slices_per_volume=8,
        augment=False,
        modality="CT"
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    # Initialize metrics
    metrics = SegmentationMetrics()
    summary = EvaluationSummary()
    
    # Evaluation loop
    model.eval()
    all_results = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            outputs = model(
                {"image": batch['image'], "text": batch['text']},
                mode="eval"
            )
            
            # Compute metrics
            pred_masks = outputs['predictions']['pred_gmasks']
            gt_masks = batch['mask']
            
            batch_metrics = metrics.compute_batch_metrics(pred_masks, gt_masks)
            per_bone_metrics = metrics.compute_per_class_metrics(
                pred_masks, gt_masks, batch['bone_names']
            )
            
            # Update summary
            summary.update(batch_metrics, batch['bone_names'])
            summary.update_per_bone(per_bone_metrics)
            
            # Store results for detailed analysis
            for i in range(len(batch['subject_ids'])):
                all_results.append({
                    'subject_id': batch['subject_ids'][i],
                    'bone_name': batch['bone_names'][i],
                    'dice': metrics.dice_coefficient(pred_masks[i:i+1], gt_masks[i:i+1]).item(),
                    'iou': metrics.iou_score(pred_masks[i:i+1], gt_masks[i:i+1]).item(),
                    'has_mask': batch['has_masks'][i]
                })
    
    # Generate report
    print("\nGenerating evaluation report...")
    generate_evaluation_report(summary, all_results, output_dir)
    
    return summary, all_results


def generate_evaluation_report(summary: EvaluationSummary, results: list, output_dir: str):
    """Generate comprehensive evaluation report."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Overall summary
    overall_summary = summary.compute_summary()
    
    print("\n=== EVALUATION RESULTS ===")
    print(f"Mean Dice Score: {overall_summary['mean_dice']:.4f} ± {overall_summary['std_dice']:.4f}")
    print(f"Mean IoU Score: {overall_summary['mean_iou']:.4f} ± {overall_summary['std_iou']:.4f}")
    print(f"Mean Sensitivity: {overall_summary['mean_sensitivity']:.4f}")
    print(f"Mean Specificity: {overall_summary['mean_specificity']:.4f}")
    
    # Per-bone results
    print("\n=== PER-BONE RESULTS ===")
    bone_results = {}
    for bone, metrics in summary.bone_metrics.items():
        mean_dice = np.mean(metrics['dice']) if metrics['dice'] else 0.0
        mean_iou = np.mean(metrics['iou']) if metrics['iou'] else 0.0
        bone_results[bone] = {'dice': mean_dice, 'iou': mean_iou}
        print(f"{bone:20s}: Dice={mean_dice:.4f}, IoU={mean_iou:.4f}")
    
    # Top and worst performers
    top_bones = summary.get_top_performers('dice', 5)
    worst_bones = summary.get_worst_performers('dice', 5)
    
    print(f"\nTop performing bones: {', '.join(top_bones)}")
    print(f"Worst performing bones: {', '.join(worst_bones)}")
    
    # Save detailed results
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(output_dir, "detailed_results.csv"), index=False)
    
    # Create visualizations
    create_evaluation_plots(summary, bone_results, output_dir)
    
    # Save summary
    with open(os.path.join(output_dir, "evaluation_summary.txt"), "w") as f:
        f.write("=== MedImageParse3D Bone Segmentation Evaluation ===\n\n")
        f.write(f"Overall Performance:\n")
        f.write(f"  Mean Dice Score: {overall_summary['mean_dice']:.4f} ± {overall_summary['std_dice']:.4f}\n")
        f.write(f"  Mean IoU Score: {overall_summary['mean_iou']:.4f} ± {overall_summary['std_iou']:.4f}\n")
        f.write(f"  Mean Sensitivity: {overall_summary['mean_sensitivity']:.4f}\n")
        f.write(f"  Mean Specificity: {overall_summary['mean_specificity']:.4f}\n\n")
        
        f.write("Per-Bone Performance:\n")
        for bone, metrics in bone_results.items():
            f.write(f"  {bone:20s}: Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}\n")
        
        f.write(f"\nTop performing bones: {', '.join(top_bones)}\n")
        f.write(f"Worst performing bones: {', '.join(worst_bones)}\n")


def create_evaluation_plots(summary: EvaluationSummary, bone_results: dict, output_dir: str):
    """Create evaluation plots and charts."""
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Per-bone performance bar chart
    bones = list(bone_results.keys())
    dice_scores = [bone_results[bone]['dice'] for bone in bones]
    iou_scores = [bone_results[bone]['iou'] for bone in bones]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Dice scores
    bars1 = ax1.bar(range(len(bones)), dice_scores, alpha=0.7)
    ax1.set_xlabel('Bone Class')
    ax1.set_ylabel('Dice Score')
    ax1.set_title('Dice Score by Bone Class')
    ax1.set_xticks(range(len(bones)))
    ax1.set_xticklabels(bones, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)
    
    # IoU scores
    bars2 = ax2.bar(range(len(bones)), iou_scores, alpha=0.7, color='orange')
    ax2.set_xlabel('Bone Class')
    ax2.set_ylabel('IoU Score')
    ax2.set_title('IoU Score by Bone Class')
    ax2.set_xticks(range(len(bones)))
    ax2.set_xticklabels(bones, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_bone_performance.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Distribution of scores
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Dice score distribution
    all_dice = []
    for metrics in summary.bone_metrics.values():
        all_dice.extend(metrics['dice'])
    
    ax1.hist(all_dice, bins=30, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Dice Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Dice Scores')
    ax1.axvline(np.mean(all_dice), color='red', linestyle='--', label=f'Mean: {np.mean(all_dice):.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # IoU score distribution
    all_iou = []
    for metrics in summary.bone_metrics.values():
        all_iou.extend(metrics['iou'])
    
    ax2.hist(all_iou, bins=30, alpha=0.7, edgecolor='black', color='orange')
    ax2.set_xlabel('IoU Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of IoU Scores')
    ax2.axvline(np.mean(all_iou), color='red', linestyle='--', label=f'Mean: {np.mean(all_iou):.3f}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "score_distributions.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Correlation between Dice and IoU
    plt.figure(figsize=(10, 8))
    
    for bone in bones:
        if bone in summary.bone_metrics:
            dice_vals = summary.bone_metrics[bone]['dice']
            iou_vals = summary.bone_metrics[bone]['iou']
            plt.scatter(dice_vals, iou_vals, alpha=0.6, label=bone, s=20)
    
    plt.xlabel('Dice Score')
    plt.ylabel('IoU Score')
    plt.title('Dice vs IoU Score Correlation')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Correlation')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dice_iou_correlation.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate bone segmentation model')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data', type=str, required=True, help='Path to test dataset')
    parser.add_argument('--output', type=str, required=True, help='Output directory for results')
    
    args = parser.parse_args()
    
    # Run evaluation
    summary, results = evaluate_model(args.model, args.data, args.output)
    
    print(f"\nEvaluation completed! Results saved to {args.output}")


if __name__ == "__main__":
    main()
