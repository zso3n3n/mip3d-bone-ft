import os
import glob
import logging
import random
import numpy as np
import torch
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
from scipy.ndimage import rotate, zoom
from skimage.transform import resize


class MedicalTransforms:
    """Medical imaging transforms using nibabel and scipy - no torchvision dependency."""
    
    @staticmethod
    def normalize_intensity(volume, percentiles=(1, 99)):
        valid_voxels = volume[volume > 0]
        if len(valid_voxels) > 0:
            p_low, p_high = np.percentile(valid_voxels, percentiles)
            volume = np.clip(volume, p_low, p_high)
            return (volume - p_low) / (p_high - p_low + 1e-8)
        return volume
    
    @staticmethod
    def resize_volume(volume, target_shape, order=1):
        zoom_factors = [t/s for t, s in zip(target_shape, volume.shape)]
        return zoom(volume, zoom_factors, order=order)
    
    @staticmethod
    def random_rotation_2d(image, mask, max_angle=10):
        if random.random() > 0.5:
            angle = random.uniform(-max_angle, max_angle)
            return rotate(image, angle, reshape=False, order=1), rotate(mask, angle, reshape=False, order=0)
        return image, mask
    
    @staticmethod
    def random_flip_2d(image, mask, probability=0.5):
        if random.random() < probability:
            return np.fliplr(image), np.fliplr(mask)
        return image, mask
    
    @staticmethod
    def random_scaling(image, mask, scale_range=(0.9, 1.1), target_size=512):
        if random.random() > 0.5:
            scale = random.uniform(*scale_range)
            img_scaled = zoom(image, scale, order=1)
            mask_scaled = zoom(mask, scale, order=0)
            img_scaled = resize(img_scaled, (target_size, target_size), order=1, preserve_range=True)
            mask_scaled = resize(mask_scaled, (target_size, target_size), order=0, preserve_range=True)
            return img_scaled, mask_scaled
        return image, mask
    
    @staticmethod
    def random_intensity_adjustment(image, intensity_range=(0.9, 1.1)):
        if random.random() > 0.5:
            factor = random.uniform(*intensity_range)
            return np.clip(image * factor, 0, 1)
        return image
    
    @staticmethod
    def add_gaussian_noise(image, noise_std=0.01):
        if random.random() > 0.5:
            noise = np.random.normal(0, noise_std, image.shape)
            return np.clip(image + noise, 0, 1)
        return image
    
    @staticmethod
    def to_tensor(array):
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
        train_split: float = 0.8,
        val_split: float = 0.2,
        test_split: float = 0.0,
        train_slice_sample_percent: float = 0.5,
        val_slice_sample_percent: float = 0.5,
        subject_sample_percent: float = 0.5,
        train_positive_slice_ratio: float = 0.75,
        seed: int = 42,
    ):
        self.data_path = data_path
        self.split = split
        self.image_size = image_size
        self.slice_thickness = slice_thickness
        self.intensity_clip_percentiles = intensity_clip_percentiles
        self.augmentation = augmentation or {}
        self.bone_classes = bone_classes or {}
        self.text_prompts = text_prompts or {}
        self.train_slice_sample_percent = train_slice_sample_percent
        self.train_positive_slice_ratio = train_positive_slice_ratio
        self.val_slice_sample_percent = val_slice_sample_percent
        self.subject_sample_percent = subject_sample_percent

        # reproducible sampling
        random.seed(seed)
        np.random.seed(seed)

        # Load, split, augment
        self.samples = self._load_samples()

        # Subsample subjects if specified
        if 0.0 < self.subject_sample_percent < 1.0:
            all_subjects = sorted(set(s['subject_id'] for s in self.samples))  # sorted for determinism
            n_sub = min(max(1, int(len(all_subjects) * self.subject_sample_percent)), len(all_subjects))
            chosen_subjects = set(random.sample(all_subjects, n_sub))
            self.samples = [s for s in self.samples if s['subject_id'] in chosen_subjects]
            logging.info(f"Subject-level subsampling (pre-split): using {n_sub}/{len(all_subjects)} subjects ({self.subject_sample_percent*100:.1f}%)")

        # Split data into train/val/test
        self._split_data(train_split, val_split, test_split)
        self._setup_augmentations()

        # nibabel mmap cache
        self.mmap_cache: Dict[str, nib.Nifti1Image] = {}

        # Build per-slice index list, applying sampling for training
        self.slice_map: List[Dict] = []
        for sample in self.samples:
            img_path = sample['image_path']
            if img_path not in self.mmap_cache:
                self.mmap_cache[img_path] = nib.load(img_path, mmap=True)
            nii_img = self.mmap_cache[img_path]
            depth = nii_img.shape[2]

            all_slices = list(range(0, depth, self.slice_thickness))

            # === keep a guaranteed fraction of positive slices when building slice_map
            if self.split == 'train' and 0.0 < self.train_positive_slice_ratio < 1.0:
                mask_data = np.array(nib.load(sample['mask_path']).dataobj)
                pos_slices = [z for z in all_slices if np.any(mask_data[:, :, z])]
                neg_slices = list(set(all_slices) - set(pos_slices))
                k_pos = max(1, int(len(pos_slices) * self.train_positive_slice_ratio))
                k_neg = max(1, int(len(neg_slices) * self.train_slice_sample_percent))
                chosen = random.sample(pos_slices, min(k_pos, len(pos_slices))) + \
                         random.sample(neg_slices, min(k_neg, len(neg_slices)))
                random.shuffle(chosen)
            elif 0.0 < self.train_slice_sample_percent < 1.0 and self.split == 'train':
                k = max(1, int(len(all_slices) * self.train_slice_sample_percent))
                chosen = random.sample(all_slices, k)
            elif 0.0 < self.val_slice_sample_percent < 1.0 and self.split == 'val':
                k = max(1, int(len(all_slices) * self.val_slice_sample_percent))
                chosen = random.sample(all_slices, k)
            else:
                chosen = all_slices

            for z in chosen:
                entry = {**sample, 'slice_idx': z}
                self.slice_map.append(entry)

        # Log a summary of the dataset and sample
        num_subjects = len(set(s['subject_id'] for s in self.samples))
        num_volumes = len(self.samples)
        num_slices = len(self.slice_map)
        logging.info(f"TotalSegKSHDataset initialized: {self.split} split with {num_subjects} subjects, {num_volumes} volumes, {num_slices} slices.")
        if self.split == 'train':
            logging.info(f"Using {self.train_slice_sample_percent*100:.1f}% of slices per volume for {self.split}.")

    def _load_samples(self) -> List[Dict]:
        samples = []
        for root, _, files in os.walk(self.data_path):
            if 'image.nii.gz' in files:
                sd = root
                image_path = os.path.join(sd, 'image.nii.gz')
                mask_files = glob.glob(os.path.join(sd, '*_mask.nii.gz'))
                for mf in mask_files:
                    bone_name = os.path.basename(mf).replace('_mask.nii.gz', '')
                    prompt = next((p for k,p in self.text_prompts.items() if k in bone_name), None)
                    if prompt:
                        samples.append({
                            'image_path': image_path,
                            'mask_path': mf,
                            'bone_name': bone_name,
                            'text_prompt': prompt,
                            'subject_id': os.path.basename(sd)
                        })
        return samples

    def _split_data(self, train_split, val_split, test_split):
        subj_groups: Dict[str, List[Dict]] = {}
        for s in self.samples:
            subj_groups.setdefault(s['subject_id'], []).append(s)
        subs = list(subj_groups.keys())
        random.shuffle(subs)
        n_train = int(len(subs) * train_split)
        n_val   = int(len(subs) * val_split)
        train_sub = subs[:n_train]
        val_sub   = subs[n_train:n_train+n_val]
        test_sub  = subs[n_train+n_val:] if test_split > 0 else []
        splits = {'train': train_sub, 'val': val_sub, 'test': test_sub}
        self.samples = [s for s in self.samples if s['subject_id'] in splits[self.split]]

    def _setup_augmentations(self):
        if self.split != 'train':
            return
        aug = self.augmentation
        self.rotation_range   = aug.get('rotation_range', 10)
        self.scaling_range    = aug.get('scaling_range', [0.9,1.1])
        self.intensity_range  = aug.get('intensity_range', [0.9,1.1])
        self.flip_probability = aug.get('flip_probability', 0.5)

    def _pad_to_square(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape
        if h == w:
            return arr
        size = max(h, w)
        pad_h = (size - h) // 2
        pad_w = (size - w) // 2
        padded = np.zeros((size, size), dtype=arr.dtype)
        padded[pad_h:pad_h+h, pad_w:pad_w+w] = arr
        return padded

    def __len__(self) -> int:
        return len(self.slice_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        meta = self.slice_map[idx]
        z = meta['slice_idx']
        # lazy-load
        img_p = meta['image_path']
        msk_p = meta['mask_path']
        if img_p not in self.mmap_cache:
            self.mmap_cache[img_p] = nib.load(img_p, mmap=True)
        if msk_p not in self.mmap_cache:
            self.mmap_cache[msk_p] = nib.load(msk_p, mmap=True)
        nii_img = self.mmap_cache[img_p]
        nii_msk = self.mmap_cache[msk_p]

        img2d = np.array(nii_img.dataobj[:,:,z])
        msk2d = (np.array(nii_msk.dataobj[:,:,z]) > 0).astype(np.uint8)

        # preprocess & resize
        img2d = MedicalTransforms.normalize_intensity(img2d, self.intensity_clip_percentiles)
        img2d = self._pad_to_square(img2d)
        msk2d = self._pad_to_square(msk2d)
        img2d = resize(img2d, (self.image_size, self.image_size), order=1, preserve_range=True)
        msk2d = resize(msk2d, (self.image_size, self.image_size), order=0, preserve_range=True)

        # augment only during training
        if self.split == 'train':
            img2d, msk2d = MedicalTransforms.random_rotation_2d(img2d, msk2d, self.rotation_range)
            img2d, msk2d = MedicalTransforms.random_scaling(img2d, msk2d, self.scaling_range, self.image_size)
            img2d = MedicalTransforms.random_intensity_adjustment(img2d, self.intensity_range)
            img2d, msk2d = MedicalTransforms.random_flip_2d(img2d, msk2d, self.flip_probability)
            img2d = MedicalTransforms.add_gaussian_noise(img2d)

        # to tensor (RGB image, single-channel mask)
        img_rgb      = np.stack([img2d]*3, axis=2)
        image_tensor = MedicalTransforms.to_tensor(img_rgb).permute(2,0,1)
        mask_tensor  = MedicalTransforms.to_tensor(msk2d).unsqueeze(0)

        return {
            'image':     image_tensor,
            'mask':      mask_tensor,
            'slice_idx': z,
            'text':      meta['text_prompt'],
            'bone_name': meta['bone_name'],
            'subject_id':meta['subject_id'],
            'image_path': meta['image_path'],
            'mask_path': meta['mask_path']
        }


def create_dataloaders(data_path: str, config: Dict, world_size: int = 1, rank: int = 0):
    dataset_cfg = config['dataset'].copy()
    dataset_cfg.pop('data_path', None)
    dataset_cfg.pop('validation_subject_viewer', None)
    train_ds = TotalSegKSHDataset(data_path=data_path, split='train', **dataset_cfg)
    val_ds   = TotalSegKSHDataset(data_path=data_path, split='val',   **dataset_cfg)
    test_ds  = TotalSegKSHDataset(data_path=data_path, split='test',  **dataset_cfg)

    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_ds, world_size, rank)
        val_sampler   = DistributedSampler(val_ds, world_size, rank)
        test_sampler  = DistributedSampler(test_ds, world_size, rank)
    else:
        train_sampler = val_sampler = test_sampler = None

    loaders = []
    for ds, sampler, shuffle in [
        (train_ds, train_sampler, True),
        (val_ds,   val_sampler,   False),
        (test_ds,  test_sampler,  False)
    ]:
        loaders.append(
            DataLoader(
                ds,
                batch_size     = config['training']['batch_size'],
                sampler        = sampler,
                shuffle        = (sampler is None and shuffle),
                **config['data_loading']
            )
        )
    return tuple(loaders)
