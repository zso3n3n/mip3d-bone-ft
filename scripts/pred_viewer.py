#!/usr/bin/env python3
"""Prediction viewer for examining model outputs stored in AzureML job folders.

This script downloads a subject folder from an AzureML job's output directory
and launches an interactive viewer displaying the ground truth mask overlayed
with the predicted mask.
"""

import argparse
import shutil
import os
from pathlib import Path
from scipy.ndimage import zoom

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons

from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

from dotenv import load_dotenv, find_dotenv

# Reuse the default viewer for basic functionality

class PredictionViewer:
    """Interactive viewer for prediction vs ground truth overlays, with subject selection."""

    def __init__(self, subjects_dir: Path):
        self.subjects_dir = Path(subjects_dir)
        self.subjects = sorted([d.name for d in self.subjects_dir.iterdir() if d.is_dir()])
        if not self.subjects:
            raise ValueError("No subject folders found in directory")
        self.selected_subject = self.subjects[0]
        self.load_subject(self.selected_subject)
        self.setup_plot()

    def _ensure_3d(self, data: np.ndarray) -> np.ndarray:
        """Return a 3-D array from ``data`` by dropping leading dims and squeezing."""
        arr = np.asarray(data)
        while arr.ndim > 3:
            arr = arr[0]
        arr = np.squeeze(arr)
        if arr.ndim == 2:
            arr = arr[..., np.newaxis]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3-D data, got shape {arr.shape}")
        return arr

    def _resize_volume(self, volume: np.ndarray, target_shape: tuple, order: int = 0) -> np.ndarray:
        """Resize ``volume`` to ``target_shape`` using nearest-neighbor interpolation."""
        factors = [t / s for t, s in zip(target_shape, volume.shape)]
        return zoom(volume, factors, order=order)

    def load_subject(self, subject_name):
        subject_dir = self.subjects_dir / subject_name
        self.image_path = subject_dir / "image.nii.gz"
        if not self.image_path.exists():
            raise FileNotFoundError(f"Image not found: {self.image_path}")

        self.image_nifti = nib.load(str(self.image_path))
        self.image_data = self._ensure_3d(self.image_nifti.get_fdata())
        self.shape = self.image_data.shape

        gt_mask_paths = [p for p in sorted(subject_dir.glob("*_mask.nii.gz")) if not p.name.startswith("pred_")]
        self.bones = []
        self.gt_masks = {}
        self.pred_masks = {}

        for gt_path in gt_mask_paths:
            bone = gt_path.name.replace("_mask.nii.gz", "")
            pred_path = subject_dir / f"pred_{bone}_mask.nii.gz"
            if not pred_path.exists():
                print(f"Warning: Prediction mask not found for bone '{bone}' in subject '{subject_dir.name}'")
                continue
            self.bones.append(bone)
            # Avoid squeezing mask data so we maintain a 3D array even if a
            # dimension is of size one. This prevents indexing errors when
            # displaying slices.
            gt_volume = self._ensure_3d(nib.load(str(gt_path)).get_fdata())
            pred_volume = self._ensure_3d(nib.load(str(pred_path)).get_fdata())

            if gt_volume.shape != self.shape:
                gt_volume = self._resize_volume(gt_volume, self.shape, order=0)
            if pred_volume.shape != self.shape:
                pred_volume = self._resize_volume(pred_volume, self.shape, order=0)

            self.gt_masks[bone] = gt_volume
            self.pred_masks[bone] = pred_volume
            print(f"Loaded subject {subject_name}\nBone: {bone}, GT shape: {self.gt_masks[bone].shape}, Pred shape: {self.pred_masks[bone].shape}")
            print(f"Image shape: {self.image_data.shape}")

        if not self.bones:
            raise ValueError(f"No ground truth/prediction pairs found in {subject_dir.name}")

        self.current_axial = self.shape[2] // 2
        self.current_sagittal = self.shape[0] // 2
        self.current_coronal = self.shape[1] // 2
        self.selected_bone = self.bones[0]

    def setup_plot(self):
        self.fig = plt.figure(figsize=(20, 12))
        self.fig.suptitle('Prediction Viewer', fontsize=16)

        self.ax_subject = plt.subplot(2, 5, 1)
        self.ax_axial = plt.subplot(2, 5, 2)
        self.ax_sagittal = plt.subplot(2, 5, 3)
        self.ax_coronal = plt.subplot(2, 5, 4)
        ax_radio = plt.subplot(2, 5, 5)
        ax_radio.set_title('Select Bone')

        self.subject_buttons = RadioButtons(self.ax_subject, self.subjects, active=0)
        self.subject_buttons.on_clicked(self.select_subject)
        for label in self.subject_buttons.labels:
            label.set_fontsize(12)

        self.radio_buttons = RadioButtons(ax_radio, self.bones, active=0)
        self.radio_buttons.on_clicked(self.select_bone)
        for label in self.radio_buttons.labels:
            label.set_fontsize(16)

        ax_slider_axial = plt.subplot(2, 5, 7)
        ax_slider_sagittal = plt.subplot(2, 5, 8)
        ax_slider_coronal = plt.subplot(2, 5, 9)

        self.slider_axial = Slider(ax_slider_axial, 'Axial', 0, self.shape[2]-1, valinit=self.current_axial, valfmt='%d')
        self.slider_sagittal = Slider(ax_slider_sagittal, 'Sagittal', 0, self.shape[0]-1, valinit=self.current_sagittal, valfmt='%d')
        self.slider_coronal = Slider(ax_slider_coronal, 'Coronal', 0, self.shape[1]-1, valinit=self.current_coronal, valfmt='%d')

        self.slider_axial.on_changed(self.update_axial)
        self.slider_sagittal.on_changed(self.update_sagittal)
        self.slider_coronal.on_changed(self.update_coronal)

        self.update_display()
        plt.tight_layout()

    def select_subject(self, subject_name):
        self.selected_subject = subject_name
        self.load_subject(subject_name)
        # Update bone radio buttons
        self.radio_buttons.labels = []
        self.radio_buttons.ax.clear()
        self.radio_buttons = RadioButtons(self.radio_buttons.ax, self.bones, active=0)
        self.radio_buttons.on_clicked(self.select_bone)
        for label in self.radio_buttons.labels:
            label.set_fontsize(16)
        self.selected_bone = self.bones[0]
        self.update_display()

    def select_bone(self, bone):
        self.selected_bone = bone
        self.update_display()

    def update_axial(self, val):
        self.current_axial = int(self.slider_axial.val)
        self.update_display()

    def update_sagittal(self, val):
        self.current_sagittal = int(self.slider_sagittal.val)
        self.update_display()

    def update_coronal(self, val):
        self.current_coronal = int(self.slider_coronal.val)
        self.update_display()

    def update_display(self):
        self.ax_axial.clear()
        self.ax_sagittal.clear()
        self.ax_coronal.clear()

        def _get_slice(data, axis, index):
            """Return a 2D slice from ``data`` without dropping singleton dimensions."""
            slice_ = np.take(data, index, axis=axis)
            if slice_.ndim > 2:
                # If there are unexpected extra dimensions, keep selecting the first
                # element along the leading axes until only 2 remain.
                while slice_.ndim > 2:
                    slice_ = slice_[0]
            return slice_

        axial_slice = _get_slice(self.image_data, 2, self.current_axial)
        sagittal_slice = _get_slice(self.image_data, 0, self.current_sagittal)
        coronal_slice = _get_slice(self.image_data, 1, self.current_coronal)

        self.ax_axial.imshow(axial_slice.T, cmap='gray', origin='lower')
        self.ax_sagittal.imshow(sagittal_slice.T, cmap='gray', origin='lower')
        self.ax_coronal.imshow(coronal_slice.T, cmap='gray', origin='lower')

        gt = self.gt_masks[self.selected_bone]
        pred = self.pred_masks[self.selected_bone]

        mask_axial = np.ma.masked_where(
            _get_slice(gt, 2, self.current_axial) == 0,
            _get_slice(gt, 2, self.current_axial),
        )
        mask_sagittal = np.ma.masked_where(
            _get_slice(gt, 0, self.current_sagittal) == 0,
            _get_slice(gt, 0, self.current_sagittal),
        )
        mask_coronal = np.ma.masked_where(
            _get_slice(gt, 1, self.current_coronal) == 0,
            _get_slice(gt, 1, self.current_coronal),
        )

        pred_axial = np.ma.masked_where(
            _get_slice(pred, 2, self.current_axial) == 0,
            _get_slice(pred, 2, self.current_axial),
        )
        pred_sagittal = np.ma.masked_where(
            _get_slice(pred, 0, self.current_sagittal) == 0,
            _get_slice(pred, 0, self.current_sagittal),
        )
        pred_coronal = np.ma.masked_where(
            _get_slice(pred, 1, self.current_coronal) == 0,
            _get_slice(pred, 1, self.current_coronal),
        )

        self.ax_axial.imshow(mask_axial.T, cmap='spring', origin='lower', alpha=0.6)
        self.ax_sagittal.imshow(mask_sagittal.T, cmap='spring', origin='lower', alpha=0.6)
        self.ax_coronal.imshow(mask_coronal.T, cmap='spring', origin='lower', alpha=0.6)

        self.ax_axial.imshow(pred_axial.T, cmap='winter', origin='lower', alpha=0.6)
        self.ax_sagittal.imshow(pred_sagittal.T, cmap='winter', origin='lower', alpha=0.6)
        self.ax_coronal.imshow(pred_coronal.T, cmap='winter', origin='lower', alpha=0.6)

        self.ax_axial.set_title(f'Axial slice {self.current_axial}')
        self.ax_sagittal.set_title(f'Sagittal slice {self.current_sagittal}')
        self.ax_coronal.set_title(f'Coronal slice {self.current_coronal}')

        self.ax_axial.axhline(y=self.current_coronal, color='red', linewidth=0.5, alpha=0.7)
        self.ax_axial.axvline(x=self.current_sagittal, color='green', linewidth=0.5, alpha=0.7)
        self.ax_sagittal.axhline(y=self.current_axial, color='blue', linewidth=0.5, alpha=0.7)
        self.ax_sagittal.axvline(x=self.current_coronal, color='red', linewidth=0.5, alpha=0.7)
        self.ax_coronal.axhline(y=self.current_axial, color='blue', linewidth=0.5, alpha=0.7)
        self.ax_coronal.axvline(x=self.current_sagittal, color='green', linewidth=0.5, alpha=0.7)

        self.fig.canvas.draw()

    def show(self):
        plt.show()


def download_subjects(job_name: str, dest: Path) -> Path:
    """Download subject folder from job outputs to destination directory."""

    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=os.getenv("SUBSCRIPTION_ID"),
        resource_group_name=os.getenv("RESOURCE_GROUP"),
        workspace_name=os.getenv("WORKSPACE_NAME")
    )

    # Download the entire output_dir to dest
    ml_client.jobs.download(
        name=job_name,
        output_name="output_dir",
        download_path=dest,
    )

    return

def main():
    load_dotenv(find_dotenv(), override=True)
    parser = argparse.ArgumentParser(description="View predictions for all subjects in a job")
    parser.add_argument("job_name", type=str, help="AzureML job name")
    args = parser.parse_args()

    work_dir = Path(f"data/pred_viewer/{args.job_name}")
    if work_dir.exists():
        print(f"Directory: {work_dir} already exists... SKIPPING DOWNLOAD")
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading job {args.job_name} outputs to {work_dir}")
        download_subjects(args.job_name, work_dir)
    
    subjects_dir = work_dir/"named-outputs"/"output_dir"/"model"/"best_preds"

    viewer = PredictionViewer(subjects_dir)
    viewer.show()
    #shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()


'''
USAGE

python scripts/pred_viewer.py <job_name>

'''
