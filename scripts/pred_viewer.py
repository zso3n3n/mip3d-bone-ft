#!/usr/bin/env python3
"""Prediction viewer for examining model outputs stored in AzureML job folders.

This script downloads a subject folder from an AzureML job's output directory
and launches an interactive viewer displaying the ground truth mask overlayed
with the predicted mask.
"""

import argparse
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons

from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

# Reuse the default viewer for basic functionality

class PredictionViewer:
    """Interactive viewer for prediction vs ground truth overlays."""

    def __init__(self, subject_dir: Path):
        self.subject_dir = Path(subject_dir)
        self.image_path = self.subject_dir / "image.nii.gz"
        if not self.image_path.exists():
            raise FileNotFoundError(f"Image not found: {self.image_path}")

        # Load base image
        self.image_nifti = nib.load(str(self.image_path))
        self.image_data = self.image_nifti.get_fdata()

        # Handle 2D images or channel-first images saved from training
        if self.image_data.ndim == 2:
            self.image_data = self.image_data[..., np.newaxis]
        elif self.image_data.ndim == 3 and self.image_data.shape[0] == 3:
            # Convert from (C, H, W) to (H, W, C)
            self.image_data = np.transpose(self.image_data, (1, 2, 0))

        self.shape = self.image_data.shape

        # Load mask pairs
        self.bones = []
        self.gt_masks = {}
        self.pred_masks = {}

        for gt_path in sorted(self.subject_dir.glob("*_mask.nii.gz")):
            if gt_path.name.startswith("pred_"):
                continue
            bone = gt_path.stem.replace("_mask", "")
            pred_path = self.subject_dir / f"pred_{bone}_mask.nii.gz"
            if not pred_path.exists():
                continue
            self.bones.append(bone)
            gt_data = nib.load(str(gt_path)).get_fdata()
            pred_data = nib.load(str(pred_path)).get_fdata()

            if gt_data.ndim == 2:
                gt_data = gt_data[..., np.newaxis]
            if pred_data.ndim == 2:
                pred_data = pred_data[..., np.newaxis]

            self.gt_masks[bone] = gt_data
            self.pred_masks[bone] = pred_data

        if not self.bones:
            raise ValueError("No ground truth/prediction pairs found")

        self.current_axial = self.shape[2] // 2
        self.current_sagittal = self.shape[0] // 2
        self.current_coronal = self.shape[1] // 2
        self.selected_bone = self.bones[0]

        self.setup_plot()

    def setup_plot(self):
        self.fig = plt.figure(figsize=(18, 12))
        self.fig.suptitle(f'Prediction Viewer: {self.subject_dir.name}', fontsize=16)

        self.ax_axial = plt.subplot(2, 4, 1)
        self.ax_sagittal = plt.subplot(2, 4, 2)
        self.ax_coronal = plt.subplot(2, 4, 3)

        ax_slider_axial = plt.subplot(2, 4, 5)
        ax_slider_sagittal = plt.subplot(2, 4, 6)
        ax_slider_coronal = plt.subplot(2, 4, 7)

        ax_radio = plt.subplot(2, 4, 4)
        ax_radio.set_title('Select Bone')
        self.radio_buttons = RadioButtons(ax_radio, self.bones, active=0)
        self.radio_buttons.on_clicked(self.select_bone)
        for label in self.radio_buttons.labels:
            label.set_fontsize(16)

        self.slider_axial = Slider(ax_slider_axial, 'Axial', 0, self.shape[2]-1, valinit=self.current_axial, valfmt='%d')
        self.slider_sagittal = Slider(ax_slider_sagittal, 'Sagittal', 0, self.shape[0]-1, valinit=self.current_sagittal, valfmt='%d')
        self.slider_coronal = Slider(ax_slider_coronal, 'Coronal', 0, self.shape[1]-1, valinit=self.current_coronal, valfmt='%d')

        self.slider_axial.on_changed(self.update_axial)
        self.slider_sagittal.on_changed(self.update_sagittal)
        self.slider_coronal.on_changed(self.update_coronal)

        self.update_display()
        plt.tight_layout()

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

        axial_slice = self.image_data[:, :, self.current_axial]
        sagittal_slice = self.image_data[self.current_sagittal, :, :]
        coronal_slice = self.image_data[:, self.current_coronal, :]

        self.ax_axial.imshow(axial_slice.T, cmap='gray', origin='lower')
        self.ax_sagittal.imshow(sagittal_slice.T, cmap='gray', origin='lower')
        self.ax_coronal.imshow(coronal_slice.T, cmap='gray', origin='lower')

        gt = self.gt_masks[self.selected_bone]
        pred = self.pred_masks[self.selected_bone]

        mask_axial = np.ma.masked_where(gt[:, :, self.current_axial] == 0, gt[:, :, self.current_axial])
        mask_sagittal = np.ma.masked_where(gt[self.current_sagittal, :, :] == 0, gt[self.current_sagittal, :, :])
        mask_coronal = np.ma.masked_where(gt[:, self.current_coronal, :] == 0, gt[:, self.current_coronal, :])

        pred_axial = np.ma.masked_where(pred[:, :, self.current_axial] == 0, pred[:, :, self.current_axial])
        pred_sagittal = np.ma.masked_where(pred[self.current_sagittal, :, :] == 0, pred[self.current_sagittal, :, :])
        pred_coronal = np.ma.masked_where(pred[:, self.current_coronal, :] == 0, pred[:, self.current_coronal, :])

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


def download_subject(job_name: str, subject: str, dest: Path) -> Path:
    """Download subject folder from job outputs to destination directory."""
    ml_client = MLClient.from_config(DefaultAzureCredential())
    job = ml_client.jobs.get(job_name)
    output_uri = job.outputs["output_dir"].uri

    if not output_uri.startswith("azureml://"):
        raise ValueError(f"Unexpected output uri: {output_uri}")

    parts = output_uri.split("/")
    datastore_name = parts[3]
    relative_path = "/".join(parts[5:])
    target_path = f"{relative_path}/model/best_preds/{subject}"

    ml_client.datastores.download(
        name=datastore_name,
        path=target_path,
        output_path=dest,
        overwrite=True,
    )
    return dest / subject


def main():
    parser = argparse.ArgumentParser(description="View predictions for a job subject")
    parser.add_argument("job_name", type=str, help="AzureML job name")
    parser.add_argument("subject", type=str, help="Subject folder name, e.g. s0000")
    args = parser.parse_args()

    work_dir = Path("data/pred_viewer")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    subject_dir = download_subject(args.job_name, args.subject, work_dir)

    viewer = PredictionViewer(subject_dir)
    viewer.show()

    shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
