"""
Inference script for the fine-tuned MedImageParse3D bone segmentation model.
"""

import os
import argparse
import torch
import numpy as np
import nibabel as nib
from typing import List, Dict, Tuple
import yaml

from model import MedImageParse3DFinetune
from MedImageParse3d.inference_utils.inference_3D import inference_3D
import hydra
from hydra.core.global_hydra import GlobalHydra


class BoneSegmentationInference:
    """Inference class for bone segmentation."""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Initialize inference model.
        
        Args:
            model_path: Path to the fine-tuned model checkpoint
            device: Device to run inference on
        """
        self.device = torch.device(device)
        self.model = self._load_model(model_path)
        self.bone_classes = [
            "femur left", "femur right", "tibia left", "tibia right",
            "fibula left", "fibula right", "patella left", "patella right", 
            "humerus left", "humerus right", "scapula left", "scapula right",
            "clavicle left", "clavicle right", "hip left", "hip right", "sacrum"
        ]
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load the fine-tuned model."""
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint.get('config', {})
        
        # Initialize base model
        GlobalHydra.instance().clear()
        hydra.initialize(config_path="./MedImageParse3d/configs", job_name="inference", version_base="1.1")
        cfg = hydra.compose(config_name="seem_model")
        base_model = hydra.utils.instantiate(cfg, _convert_="object")
        
        # Create fine-tuned model
        model = MedImageParse3DFinetune(
            base_model=base_model,
            num_bone_classes=config.get('model', {}).get('num_bone_classes', 17)
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print("Model loaded successfully")
        return model
    
    def segment_bones(
        self, 
        image_path: str, 
        target_bones: List[str] = None,
        output_dir: str = None,
        save_individual: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Segment bones from CT image.
        
        Args:
            image_path: Path to input CT image (.nii.gz)
            target_bones: List of bones to segment (if None, segment all)
            output_dir: Directory to save output masks
            save_individual: Whether to save individual bone masks
            
        Returns:
            Dictionary of bone masks
        """
        
        # Load image
        nii_img = nib.load(image_path)
        image_data = nii_img.get_fdata().astype(np.float32)
        
        print(f"Loaded image: {image_data.shape}")
        
        # Default to all bones if not specified
        if target_bones is None:
            target_bones = self.bone_classes
        
        # Segment each bone
        bone_masks = {}
        
        for bone_name in target_bones:
            print(f"Segmenting {bone_name}...")
            
            # Run inference
            mask = inference_3D(
                model=self.model,
                image_data=image_data,
                prompt=bone_name,
                modality="CT",
                bs=8,  # Batch size for inference
                image_size=512
            )
            
            bone_masks[bone_name] = mask
            
            # Save individual mask if requested
            if save_individual and output_dir:
                self._save_mask(
                    mask, 
                    nii_img.affine,
                    nii_img.header,
                    os.path.join(output_dir, f"{bone_name.replace(' ', '_')}_mask.nii.gz")
                )
        
        # Create combined mask with different labels for each bone
        if output_dir:
            self._save_combined_mask(bone_masks, nii_img.affine, nii_img.header, output_dir)
        
        return bone_masks
    
    def _save_mask(self, mask: np.ndarray, affine: np.ndarray, header, output_path: str):
        """Save mask as NIfTI file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Create NIfTI image
        mask_img = nib.Nifti1Image(mask.astype(np.uint8), affine, header)
        nib.save(mask_img, output_path)
        
        print(f"Saved mask: {output_path}")
    
    def _save_combined_mask(
        self, 
        bone_masks: Dict[str, np.ndarray],
        affine: np.ndarray,
        header,
        output_dir: str
    ):
        """Save combined mask with different labels for each bone."""
        
        # Get image shape from first mask
        first_mask = next(iter(bone_masks.values()))
        combined_mask = np.zeros_like(first_mask, dtype=np.uint8)
        
        # Assign different label to each bone
        for i, (bone_name, mask) in enumerate(bone_masks.items(), 1):
            combined_mask[mask > 0] = i
        
        # Save combined mask
        output_path = os.path.join(output_dir, "combined_bones_mask.nii.gz")
        self._save_mask(combined_mask, affine, header, output_path)
        
        # Save label mapping
        label_mapping = {i: bone for i, bone in enumerate(bone_masks.keys(), 1)}
        label_mapping[0] = "background"
        
        mapping_path = os.path.join(output_dir, "label_mapping.yaml")
        with open(mapping_path, 'w') as f:
            yaml.dump(label_mapping, f, default_flow_style=False)
        
        print(f"Saved combined mask: {output_path}")
        print(f"Saved label mapping: {mapping_path}")
    
    def batch_inference(
        self,
        input_dir: str,
        output_dir: str,
        target_bones: List[str] = None
    ):
        """Run inference on multiple images."""
        
        # Find all NIfTI files
        image_files = []
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if file.endswith('.nii.gz') and 'mask' not in file.lower():
                    image_files.append(os.path.join(root, file))
        
        print(f"Found {len(image_files)} images for inference")
        
        # Process each image
        for i, image_path in enumerate(image_files, 1):
            print(f"\nProcessing {i}/{len(image_files)}: {os.path.basename(image_path)}")
            
            # Create subject-specific output directory
            subject_name = os.path.basename(image_path).replace('.nii.gz', '')
            subject_output_dir = os.path.join(output_dir, subject_name)
            os.makedirs(subject_output_dir, exist_ok=True)
            
            try:
                # Run segmentation
                bone_masks = self.segment_bones(
                    image_path=image_path,
                    target_bones=target_bones,
                    output_dir=subject_output_dir,
                    save_individual=True
                )
                
                print(f"Completed segmentation for {subject_name}")
                
            except Exception as e:
                print(f"Error processing {subject_name}: {str(e)}")
                continue


def main():
    parser = argparse.ArgumentParser(description='Bone segmentation inference')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--bones', nargs='+', help='Target bones to segment')
    parser.add_argument('--batch', action='store_true', help='Batch processing mode')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference_model = BoneSegmentationInference(
        model_path=args.model,
        device=args.device
    )
    
    # Run inference
    if args.batch or os.path.isdir(args.input):
        # Batch mode
        inference_model.batch_inference(
            input_dir=args.input,
            output_dir=args.output,
            target_bones=args.bones
        )
    else:
        # Single image mode
        bone_masks = inference_model.segment_bones(
            image_path=args.input,
            target_bones=args.bones,
            output_dir=args.output,
            save_individual=True
        )
        
        print(f"\nSegmentation completed!")
        print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
