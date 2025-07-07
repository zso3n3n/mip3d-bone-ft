"""
Dataset class for TotalSegmentator KSH (Knee, Shoulder, Hip) bone segmentation fine-tuning.
Handles 3D CT volumes with individual bone masks and text prompts.
"""

import os
import glob
import re
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
import random
from scipy.ndimage import rotate, zoom
from skimage import transform


class TotalSegKSHDataset(Dataset):
    """Dataset for fine-tuning MedImageParse3D on bone segmentation."""
    
    def __init__(
        self, 
        data_path: str,
        image_size: int = 512,
        slice_sampling: str = "random",  # "random", "all", "center"
        num_slices_per_volume: int = 16,
        augment: bool = True,
        modality: str = "CT"
    ):
        """
        Args:
            data_path: Path to the dataset directory containing subject folders
            image_size: Target image size for training
            slice_sampling: How to sample slices from 3D volume
            num_slices_per_volume: Number of slices to sample per volume
            augment: Whether to apply data augmentation
            modality: Image modality (CT/MRI)
        """
        self.data_path = data_path
        self.image_size = image_size
        self.slice_sampling = slice_sampling
        self.num_slices_per_volume = num_slices_per_volume
        self.augment = augment
        self.modality = modality
        
        # Define target bones for KSH (Knee, Shoulder, Hip)
        self.target_bones = {
            # Hip bones
            'femur_left', 'femur_right', 'hip_left', 'hip_right', 'sacrum',
            # Knee bones  
            'tibia_left', 'tibia_right', 'fibula_left', 'fibula_right', 
            'patella_left', 'patella_right',
            # Shoulder bones
            'humerus_left', 'humerus_right', 'scapula_left', 'scapula_right',
            'clavicula_left', 'clavicula_right'
        }
        
        self.samples = self._load_dataset()
        
    def _load_dataset(self) -> List[Dict]:
        """Load dataset samples from the directory structure."""
        samples = []
        
        subject_dirs = glob.glob(os.path.join(self.data_path, "s*"))
        for subject_dir in subject_dirs:
            subject_id = os.path.basename(subject_dir)
            image_path = os.path.join(subject_dir, "image.nii.gz")
            
            if not os.path.exists(image_path):
                continue
                
            # Find all mask files for target bones
            mask_files = glob.glob(os.path.join(subject_dir, "*_mask.nii.gz"))
            
            for mask_file in mask_files:
                bone_name = self._extract_bone_name(mask_file)
                if bone_name in self.target_bones:
                    # Generate text prompt from bone name
                    text_prompt = self._bone_name_to_text(bone_name)
                    
                    samples.append({
                        'subject_id': subject_id,
                        'image_path': image_path,
                        'mask_path': mask_file,
                        'bone_name': bone_name,
                        'text_prompt': text_prompt
                    })
        
        print(f"Loaded {len(samples)} samples from {len(subject_dirs)} subjects")
        return samples
    
    def _extract_bone_name(self, mask_path: str) -> str:
        """Extract bone name from mask filename."""
        filename = os.path.basename(mask_path)
        # Remove _mask.nii.gz suffix
        bone_name = filename.replace("_mask.nii.gz", "")
        return bone_name
    
    def _bone_name_to_text(self, bone_name: str) -> str:
        """Convert bone name to natural language prompt."""
        # Replace underscores with spaces and clean up
        text = bone_name.replace("_", " ")
        
        # Map specific bone names to better descriptions
        bone_mappings = {
            "clavicula": "clavicle",
            "femur": "femur bone",
            "tibia": "tibia bone", 
            "fibula": "fibula bone",
            "humerus": "humerus bone",
            "scapula": "scapula bone",
            "patella": "patella bone",
            "sacrum": "sacrum bone",
            "hip": "hip bone"
        }
        
        for old, new in bone_mappings.items():
            text = text.replace(old, new)
            
        return text
    
    def _load_nifti(self, path: str) -> np.ndarray:
        """Load NIfTI file and return numpy array."""
        nii = nib.load(path)
        return nii.get_fdata().astype(np.float32)
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess CT image with intensity normalization."""
        if self.modality == "CT":
            # CT-specific preprocessing
            lower_bound, upper_bound = -1024, 1024
            image = np.clip(image, lower_bound, upper_bound)
            image = (image - lower_bound) / (upper_bound - lower_bound) * 255.0
        else:
            # General preprocessing for other modalities
            lower_bound = 0
            upper_bound = np.percentile(image[image > 0], 99.9)
            image = np.clip(image, lower_bound, upper_bound)
            image = (image - lower_bound) / (upper_bound - lower_bound) * 255.0
            
        return image.astype(np.float32)
    
    def _get_slices(self, volume: np.ndarray, mask: np.ndarray) -> Tuple[List[int], bool]:
        """Get slice indices based on sampling strategy."""
        z_dim = volume.shape[2]
        
        # Find slices with mask content
        mask_slices = []
        for z in range(z_dim):
            if np.any(mask[:, :, z]):
                mask_slices.append(z)
        
        has_mask = len(mask_slices) > 0
        
        if self.slice_sampling == "random":
            if has_mask and len(mask_slices) >= self.num_slices_per_volume:
                # Sample from slices with mask content
                selected_slices = random.sample(mask_slices, self.num_slices_per_volume)
            else:
                # Fallback to random sampling across all slices
                selected_slices = random.sample(range(z_dim), 
                                              min(self.num_slices_per_volume, z_dim))
        elif self.slice_sampling == "center":
            center_z = z_dim // 2
            half_range = self.num_slices_per_volume // 2
            start_z = max(0, center_z - half_range)
            end_z = min(z_dim, center_z + half_range)
            selected_slices = list(range(start_z, end_z))
        else:  # "all"
            selected_slices = list(range(z_dim))
            
        return selected_slices, has_mask
    
    def _augment_slice(self, image_slice: np.ndarray, mask_slice: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation to image and mask slice."""
        if not self.augment:
            return image_slice, mask_slice
            
        # Random rotation (-15 to 15 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image_slice = rotate(image_slice, angle, reshape=False, mode='constant', cval=0)
            mask_slice = rotate(mask_slice, angle, reshape=False, mode='constant', cval=0)
        
        # Random scaling (0.9 to 1.1)
        if random.random() > 0.5:
            scale = random.uniform(0.9, 1.1)
            image_slice = zoom(image_slice, scale, mode='constant', cval=0)
            mask_slice = zoom(mask_slice, scale, mode='constant', cval=0)
            
            # Crop or pad to original size
            h, w = image_slice.shape
            if h != self.image_size or w != self.image_size:
                image_slice = transform.resize(image_slice, (self.image_size, self.image_size), 
                                             preserve_range=True, anti_aliasing=True)
                mask_slice = transform.resize(mask_slice, (self.image_size, self.image_size), 
                                            preserve_range=True, anti_aliasing=False)
        
        # Random intensity adjustment
        if random.random() > 0.5:
            intensity_factor = random.uniform(0.8, 1.2)
            image_slice = np.clip(image_slice * intensity_factor, 0, 255)
            
        return image_slice.astype(np.float32), (mask_slice > 0.5).astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a training sample."""
        sample = self.samples[idx]
        
        # Load image and mask
        image_volume = self._load_nifti(sample['image_path'])
        mask_volume = self._load_nifti(sample['mask_path'])
        
        # Preprocess image
        image_volume = self._preprocess_image(image_volume)
        
        # Get slice indices
        slice_indices, has_mask = self._get_slices(image_volume, mask_volume)
        
        # Sample a single slice for this iteration
        slice_idx = random.choice(slice_indices) if slice_indices else 0
        
        image_slice = image_volume[:, :, slice_idx]
        mask_slice = mask_volume[:, :, slice_idx]
        
        # Resize to target size
        image_slice = transform.resize(image_slice, (self.image_size, self.image_size), 
                                     preserve_range=True, anti_aliasing=True)
        mask_slice = transform.resize(mask_slice, (self.image_size, self.image_size), 
                                    preserve_range=True, anti_aliasing=False)
        
        # Apply augmentation
        image_slice, mask_slice = self._augment_slice(image_slice, mask_slice)
        
        # Convert to RGB (required by model)
        image_rgb = np.stack([image_slice, image_slice, image_slice], axis=2)
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_slice).unsqueeze(0).float()
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'text': sample['text_prompt'],
            'subject_id': sample['subject_id'],
            'bone_name': sample['bone_name'],
            'has_mask': has_mask,
            'slice_idx': slice_idx
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate function for batching."""
    images = torch.stack([item['image'] for item in batch])
    masks = torch.stack([item['mask'] for item in batch])
    texts = [item['text'] for item in batch]
    
    return {
        'image': images,
        'mask': masks, 
        'text': texts,
        'subject_ids': [item['subject_id'] for item in batch],
        'bone_names': [item['bone_name'] for item in batch],
        'has_masks': [item['has_mask'] for item in batch]
    }
