"""
Dataset implementation for TotalSegmentator KSH bone segmentation fine-tuning.

This module uses nibabel for NIfTI file handling and scipy for medical image transforms,
eliminating the need for torchvision which caused PIL/libtiff dependency issues.
"""

import os
import glob
import logging
import numpy as np
import torch
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
import random
from scipy.ndimage import rotate, zoom
from skimage.transform import resize


class MedicalTransforms:
    """Medical imaging transforms using nibabel and scipy - no torchvision dependency."""
    
    @staticmethod
    def normalize_intensity(volume, percentiles=(1, 99)):
        """Normalize volume intensity using percentile clipping."""
        valid_voxels = volume[volume > 0]
        if len(valid_voxels) > 0:
            p_low, p_high = np.percentile(valid_voxels, percentiles)
            volume = np.clip(volume, p_low, p_high)
            return (volume - p_low) / (p_high - p_low + 1e-8)
        return volume
    
    @staticmethod
    def resize_volume(volume, target_shape, order=1):
        """Resize volume to target shape using scipy zoom."""
        zoom_factors = [t/s for t, s in zip(target_shape, volume.shape)]
        return zoom(volume, zoom_factors, order=order)
    
    @staticmethod
    def random_rotation_2d(image, mask, max_angle=10):
        """Apply random 2D rotation to image and mask."""
        if random.random() > 0.5:
            angle = random.uniform(-max_angle, max_angle)
            rotated_image = rotate(image, angle, reshape=False, order=1)
            rotated_mask = rotate(mask, angle, reshape=False, order=0)
            return rotated_image, rotated_mask
        return image, mask
    
    @staticmethod
    def random_flip_2d(image, mask, probability=0.5):
        """Apply random horizontal flip to image and mask."""
        if random.random() < probability:
            return np.fliplr(image), np.fliplr(mask)
        return image, mask
    
    @staticmethod
    def random_scaling(image, mask, scale_range=(0.9, 1.1), target_size=512):
        """Apply random scaling with crop/pad to maintain size."""
        if random.random() > 0.5:
            scale = random.uniform(*scale_range)
            scaled_image = zoom(image, scale, order=1)
            scaled_mask = zoom(mask, scale, order=0)
            
            # Resize back to target size
            scaled_image = resize(scaled_image, (target_size, target_size), 
                                order=1, preserve_range=True)
            scaled_mask = resize(scaled_mask, (target_size, target_size), 
                               order=0, preserve_range=True)
            return scaled_image, scaled_mask
        return image, mask
    
    @staticmethod
    def random_intensity_adjustment(image, intensity_range=(0.9, 1.1)):
        """Apply random intensity adjustment."""
        if random.random() > 0.5:
            factor = random.uniform(*intensity_range)
            return np.clip(image * factor, 0, 1)
        return image
    
    @staticmethod
    def add_gaussian_noise(image, noise_std=0.01):
        """Add Gaussian noise for augmentation."""
        if random.random() > 0.5:
            noise = np.random.normal(0, noise_std, image.shape)
            return np.clip(image + noise, 0, 1)
        return image
    
    @staticmethod
    def to_tensor(array):
        """Convert numpy array to PyTorch tensor."""
        if isinstance(array, np.ndarray):
            return torch.from_numpy(array.copy()).float()
        return array


class TotalSegKSHDataset(Dataset):
    """Dataset for TotalSegmentator KSH bone segmentation."""
    
    def __init__(
        self,
        data_path: str,
        split: str = "train",
        image_size: int = 512,
        slice_thickness: int = 1,
        intensity_clip_percentiles: Tuple[float, float] = (0.5, 99.5),
        augmentation: Optional[Dict] = None,
        bone_classes: Optional[Dict] = None,
        text_prompts: Optional[Dict] = None,
        train_split: float = 0.8,     # Will be overridden by config
        val_split: float = 0.1,       # Will be overridden by config
        test_split: float = 0.1,      # Will be overridden by config
        seed: int = 42                # Will be overridden by config
    ):
        """
        Args:
            data_path: Path to the TotalSegmentator KSH dataset
            split: Dataset split ('train', 'val', 'test')
            image_size: Target image size (512x512)
            slice_thickness: Slice thickness for 3D to 2D conversion
            intensity_clip_percentiles: Intensity clipping percentiles
            augmentation: Data augmentation parameters
            bone_classes: Bone class definitions
            text_prompts: Text prompts for each bone class
            train_split: Training split ratio (from config.yaml)
            val_split: Validation split ratio (from config.yaml)
            test_split: Test split ratio (from config.yaml)
            seed: Random seed for reproducible splits (from config.yaml)
        """
        self.data_path = data_path
        self.split = split
        self.image_size = image_size
        self.slice_thickness = slice_thickness
        self.intensity_clip_percentiles = intensity_clip_percentiles
        self.augmentation = augmentation or {}
        self.bone_classes = bone_classes or {}
        self.text_prompts = text_prompts or {}
        
        # Initialize medical transforms
        self.transforms = MedicalTransforms()
        
        # Set random seed for reproducible splits
        random.seed(seed)
        np.random.seed(seed)
        
        # Validate split percentages
        split_sum = train_split + val_split + test_split
        if abs(split_sum - 1.0) > 1e-6:
            raise ValueError(f"Split percentages must sum to 1.0, got {split_sum:.6f}")
        
        if train_split <= 0 or val_split <= 0:
            raise ValueError("Train and validation splits must be > 0")
        
        if test_split < 0:
            raise ValueError("Test split must be >= 0")
                
        # Load and split data
        self.samples = self._load_samples()
        self._split_data(train_split, val_split, test_split)
        
        # Create augmentation transforms
        self._setup_augmentations()
            
    def _load_samples(self) -> List[Dict]:
        """Load all image-mask pairs from the dataset."""
        samples = []
        
        # Find all subject directories
        subject_dirs = []
        for root, dirs, files in os.walk(self.data_path):
            if any(f.endswith('image.nii.gz') for f in files):
                subject_dirs.append(root)
        
        for subject_dir in subject_dirs:
            subject_name = os.path.basename(subject_dir)
            
            # Find image file
            image_files = glob.glob(os.path.join(subject_dir, 'image.nii.gz'))
            if not image_files:
                continue
            
            image_path = image_files[0]
            
            # Find all mask files
            mask_files = glob.glob(os.path.join(subject_dir, '*_mask.nii.gz'))
            
            for mask_file in mask_files:
                # Extract bone name from filename
                mask_name = os.path.basename(mask_file).replace('_mask.nii.gz', '')
                
                # Check if this bone is in our target classes
                text_prompt = None
                for bone_key, prompt in self.text_prompts.items():
                    if bone_key in mask_name:
                        text_prompt = prompt
                        break
                
                if text_prompt:
                    samples.append({
                        'image_path': image_path,
                        'mask_path': mask_file,
                        'bone_name': mask_name,
                        'text_prompt': text_prompt,
                        'subject_id': subject_name
                    })
        
        return samples
    
    def _split_data(self, train_split: float, val_split: float, test_split: float):
        """Split data into train/val/test sets."""
        # Group samples by subject to ensure no subject leakage
        subject_samples = {}
        for sample in self.samples:
            subject_id = sample['subject_id']
            if subject_id not in subject_samples:
                subject_samples[subject_id] = []
            subject_samples[subject_id].append(sample)
                
        # Split subjects
        subjects = list(subject_samples.keys())
        random.shuffle(subjects)
        
        n_train = int(len(subjects) * train_split)
        n_val = int(len(subjects) * val_split)
        
        train_subjects = subjects[:n_train]
        val_subjects = subjects[n_train:n_train + n_val]
        
        # Only create test split if test_split > 0
        if test_split > 0.0:
            test_subjects = subjects[n_train + n_val:]
        else:
            test_subjects = []
                
        # Filter samples based on split
        if self.split == 'train':
            target_subjects = train_subjects
        elif self.split == 'val':
            target_subjects = val_subjects
        elif self.split == 'test':
            target_subjects = test_subjects
        else:
            raise ValueError(f"Unknown split: {self.split}")
        
        self.samples = [
            sample for sample in self.samples
            if sample['subject_id'] in target_subjects
        ]
    
    def _setup_augmentations(self):
        """Setup data augmentation transforms."""
        if self.split != 'train':
            return
        
        self.rotation_range = self.augmentation.get('rotation_range', 10)
        self.scaling_range = self.augmentation.get('scaling_range', [0.9, 1.1])
        self.intensity_range = self.augmentation.get('intensity_range', [0.9, 1.1])
        self.elastic_deformation = self.augmentation.get('elastic_deformation', True)
        self.flip_probability = self.augmentation.get('flip_probability', 0.5)
    
    def _load_and_preprocess_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess CT image using nibabel."""
        # Load NIfTI image
        nii_img = nib.load(image_path)
        image_data = nii_img.get_fdata()
        
        # Use our medical transforms for intensity normalization
        image_data = self.transforms.normalize_intensity(
            image_data, 
            percentiles=self.intensity_clip_percentiles
        )
        
        return image_data
    
    def _load_and_preprocess_mask(self, mask_path: str) -> np.ndarray:
        """Load and preprocess segmentation mask."""
        nii_mask = nib.load(mask_path)
        mask_data = nii_mask.get_fdata()
        
        # Convert to binary mask
        mask_data = (mask_data > 0).astype(np.uint8)
        
        return mask_data
    
    def _pad_to_square(self, image: np.ndarray) -> np.ndarray:
        """Pad image to square shape."""
        height, width = image.shape[:2]
        max_dim = max(height, width)
        
        if len(image.shape) == 3:
            padded = np.zeros((max_dim, max_dim, image.shape[2]), dtype=image.dtype)
            h_pad = (max_dim - height) // 2
            w_pad = (max_dim - width) // 2
            padded[h_pad:h_pad + height, w_pad:w_pad + width] = image
        else:
            padded = np.zeros((max_dim, max_dim), dtype=image.dtype)
            h_pad = (max_dim - height) // 2
            w_pad = (max_dim - width) // 2
            padded[h_pad:h_pad + height, w_pad:w_pad + width] = image
        
        return padded
    
    def _extract_2d_slices(self, volume: np.ndarray) -> List[np.ndarray]:
        """Extract 2D slices from 3D volume."""
        slices = []
        for i in range(0, volume.shape[2], self.slice_thickness):
            if i + self.slice_thickness <= volume.shape[2]:
                if self.slice_thickness == 1:
                    slice_2d = volume[:, :, i]
                else:
                    slice_2d = np.mean(volume[:, :, i:i + self.slice_thickness], axis=2)
                slices.append(slice_2d)
        return slices
    
    def _apply_augmentations(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentations to image and mask using medical transforms."""
        if self.split != 'train':
            return image, mask
        
        # Apply medical transforms for data augmentation
        image, mask = self.transforms.random_rotation_2d(
            image, mask, max_angle=self.rotation_range
        )
        
        image, mask = self.transforms.random_scaling(
            image, mask, 
            scale_range=self.scaling_range,
            target_size=self.image_size
        )
        
        image = self.transforms.random_intensity_adjustment(
            image, intensity_range=self.intensity_range
        )
        
        image, mask = self.transforms.random_flip_2d(
            image, mask, probability=self.flip_probability
        )
        
        # Add some noise for robustness
        image = self.transforms.add_gaussian_noise(image, noise_std=0.01)
        
        return image, mask
    
    def _convert_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """Convert grayscale image to RGB."""
        if len(image.shape) == 2:
            # Convert to RGB by replicating the channel
            rgb_image = np.stack([image, image, image], axis=2)
        else:
            rgb_image = image
        return rgb_image
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load image and mask using nibabel
        image_3d = self._load_and_preprocess_image(sample['image_path'])
        mask_3d = self._load_and_preprocess_mask(sample['mask_path'])
        
        # Extract 2D slices
        image_slices = self._extract_2d_slices(image_3d)
        mask_slices = self._extract_2d_slices(mask_3d)
        
        # Randomly select one slice for training
        slice_idx = random.randint(0, len(image_slices) - 1)
        image_2d = image_slices[slice_idx]
        mask_2d = mask_slices[slice_idx]
        
        # Pad to square
        image_2d = self._pad_to_square(image_2d)
        mask_2d = self._pad_to_square(mask_2d)
        
        # Resize to target size
        image_2d = resize(image_2d, (self.image_size, self.image_size), order=1, preserve_range=True)
        mask_2d = resize(mask_2d, (self.image_size, self.image_size), order=0, preserve_range=True)
        
        # Apply augmentations using medical transforms
        image_2d, mask_2d = self._apply_augmentations(image_2d, mask_2d)
        
        # Convert to RGB for model compatibility
        image_rgb = self._convert_to_rgb(image_2d)
        
        # Convert to tensors using medical transforms
        image_tensor = self.transforms.to_tensor(image_rgb).permute(2, 0, 1)
        mask_tensor = self.transforms.to_tensor(mask_2d).unsqueeze(0)
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'text': sample['text_prompt'],
            'bone_name': sample['bone_name'],
            'subject_id': sample['subject_id']
        }


def create_dataloaders(
    data_path: str,
    config: Dict,
    world_size: int = 1,
    rank: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders."""

    # Extract dataset config and remove data_path to avoid conflicts
    dataset_config = config['dataset'].copy()
    dataset_config.pop('data_path', None)  # Remove data_path from config to avoid conflict
    
    # Create train and val datasets
    train_dataset = TotalSegKSHDataset(
        data_path=data_path,
        split='train',
        **dataset_config
    )
    
    val_dataset = TotalSegKSHDataset(
        data_path=data_path,
        split='val',
        **dataset_config
    )
    
    # Only create test dataset if test_split > 0
    test_split = dataset_config.get('test_split', 0.0)
    if test_split > 0.0:
        test_dataset = TotalSegKSHDataset(
            data_path=data_path,
            split='test',
            **dataset_config
        )
    else:
        # Create empty test dataset for consistency
        test_dataset = TotalSegKSHDataset(
            data_path=data_path,
            split='test',
            **dataset_config
        )
    
    # Create samplers for distributed training
    train_sampler = None
    val_sampler = None
    test_sampler = None
    
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank)
        if len(test_dataset) > 0:  # Only create test sampler if there are test samples
            test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        **config['data_loading']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        sampler=val_sampler,
        shuffle=False,
        **config['data_loading']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        sampler=test_sampler,
        shuffle=False,
        **config['data_loading']
    )
    
    return train_loader, val_loader, test_loader
