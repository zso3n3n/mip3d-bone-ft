#!/usr/bin/env python3
"""
NIfTI File Viewer

A simple viewer for .nii.gz files using matplotlib.
Displays axial, sagittal, and coronal slices with interactive navigation.
"""

import argparse
import sys
import pathlib
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons


class NIfTIViewer:
    """Interactive tri‑planar viewer with GT and predicted mask overlays."""

    def __init__(self, subject_dir: str):
        self.subject_dir = pathlib.Path(subject_dir)
        if not self.subject_dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {self.subject_dir}")

        # ------------------------------------------------------------------
        # Load base image
        # ------------------------------------------------------------------
        self.image_path = self.subject_dir / "image.nii.gz"
        if not self.image_path.exists():
            raise FileNotFoundError(f"Base image not found: {self.image_path}")
        print(f"Loading base image: {self.image_path}")
        self.image_nifti = nib.load(self.image_path)
        self.image_data = self.image_nifti.get_fdata()
        self.shape = self.image_data.shape
        print(f"Image shape: {self.shape}")

        # ------------------------------------------------------------------
        # Load ground‑truth masks ( * _mask.nii.gz )
        # ------------------------------------------------------------------
        self.masks: dict[str, np.ndarray] = {}
        self.mask_paths = sorted(self.subject_dir.glob("*_mask.nii.gz"))
        # Exclude any *_pred_mask.nii.gz (handled below)
        self.mask_paths = [p for p in self.mask_paths if not p.name.endswith("_pred_mask.nii.gz")]
        if not self.mask_paths:
            raise FileNotFoundError("No ground‑truth mask files found ( *_mask.nii.gz )")
        for p in self.mask_paths:
            name = p.stem.replace("_mask", "").replace(".nii", "")
            data = nib.load(p).get_fdata()
            print(f"Loading GT mask: {name} | shape: {data.shape} | non-zero: {data.sum()}")
            if data.shape != self.shape:
                print(f"⚠️  GT mask {name} shape {data.shape} != image {self.shape}")
            self.masks[name] = data

        # ------------------------------------------------------------------
        # Load predicted masks ( *_pred_mask.nii.gz ) – optional
        # ------------------------------------------------------------------
        self.pred_masks: dict[str, np.ndarray] = {}
        self.pred_mask_paths = sorted(self.subject_dir.glob("*_pred_mask.nii.gz"))
        for p in self.pred_mask_paths:
            name = p.stem.replace("_pred_mask", "").replace(".nii", "")
            data = nib.load(p).get_fdata()
            print(f"Loading predicted mask: {name} | shape: {self.shape} | non-zero: {data.sum()}")
            if data.shape != self.shape:
                print(f"⚠️  Predicted mask {name} shape {data.shape} != image {self.shape}")
            self.pred_masks[name] = data
        if self.pred_masks:
            print(f"Found predicted masks for: {sorted(self.pred_masks.keys())}")
        else:
            print("No predicted masks found – predicted‑overlay toggle will have no effect.")

        # ------------------------------------------------------------------
        # Viewer state
        # ------------------------------------------------------------------
        self.mask_names = ["None"] + sorted(self.masks.keys())  # for the GT radio
        self.selected_mask = "None"
        self.display_mode = "GT Only"  # Options: "GT Only", "Pred Only", "Both"

        self.current_axial = self.shape[2] // 2
        self.current_sagittal = self.shape[0] // 2
        self.current_coronal = self.shape[1] // 2

        self._setup_plot()

    # ------------------------------------------------------------------
    # Matplotlib UI setup
    # ------------------------------------------------------------------
    def _setup_plot(self):
        self.fig = plt.figure(figsize=(18, 12))
        self.fig.suptitle(f"NIfTI Viewer: {self.subject_dir.name}", fontsize=16)

        # View panes -------------------------------------------------------
        self.ax_axial     = plt.subplot(2, 4, 1)
        self.ax_sagittal  = plt.subplot(2, 4, 2)
        self.ax_coronal   = plt.subplot(2, 4, 3)

        # Radio – Bone Area selection ---------------------------------------
        ax_radio_gt = plt.subplot(2, 4, 4)
        ax_radio_gt.set_title("Bone Area", fontsize=14)
        self.radio_gt = RadioButtons(ax_radio_gt, self.mask_names, active=0)
        self.radio_gt.on_clicked(self._on_select_mask)
        for lbl in self.radio_gt.labels:
            lbl.set_fontsize(12)

        # Sliders ----------------------------------------------------------
        ax_sl_ax  = plt.subplot(2, 4, 5)
        ax_sl_sag = plt.subplot(2, 4, 6)
        ax_sl_cor = plt.subplot(2, 4, 7)
        self.slider_axial = Slider(ax_sl_ax,  "Axial",     0, self.shape[2]-1, valinit=self.current_axial,    valfmt='%d')
        self.slider_sag   = Slider(ax_sl_sag, "Sagittal",  0, self.shape[0]-1, valinit=self.current_sagittal, valfmt='%d')
        self.slider_cor   = Slider(ax_sl_cor, "Coronal",   0, self.shape[1]-1, valinit=self.current_coronal,   valfmt='%d')
        self.slider_axial.on_changed(lambda _: self._update_slice("axial"))
        self.slider_sag.on_changed(lambda _: self._update_slice("sagittal"))
        self.slider_cor.on_changed(lambda _: self._update_slice("coronal"))

        # Radio – display mode (GT Only, Pred Only, Both) ---------------
        ax_radio_mode = plt.subplot(2, 4, 8)
        ax_radio_mode.set_title("Display Mode", fontsize=14)
        self.radio_mode = RadioButtons(ax_radio_mode, ["GT Only", "Pred Only", "Both", "Soft Pred"], active=0)
        self.radio_mode.on_clicked(self._on_select_mode)
        for lbl in self.radio_mode.labels:
            lbl.set_fontsize(12)

        self._draw()
        plt.tight_layout()

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_select_mask(self, label):
        self.selected_mask = label
        self._draw()

    def _on_select_mode(self, label):
        self.display_mode = label
        self._draw()

    def _update_slice(self, which):
        if which == "axial":
            self.current_axial = int(self.slider_axial.val)
        elif which == "sagittal":
            self.current_sagittal = int(self.slider_sag.val)
        elif which == "coronal":
            self.current_coronal = int(self.slider_cor.val)
        self._draw()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _draw(self):
        # Clear axes ------------------------------------------------------
        for ax in (self.ax_axial, self.ax_sagittal, self.ax_coronal):
            ax.clear()

        # Base image slices ----------------------------------------------
        axial_slice     = self.image_data[:, :, self.current_axial]
        sagittal_slice  = self.image_data[self.current_sagittal, :, :]
        coronal_slice   = self.image_data[:, self.current_coronal, :]
        self.ax_axial.imshow(axial_slice.T,    cmap='gray', origin='lower')
        self.ax_sagittal.imshow(sagittal_slice.T, cmap='gray', origin='lower')
        self.ax_coronal.imshow(coronal_slice.T,  cmap='gray', origin='lower')

        # Overlay – GT ----------------------------------------------------
        if self.selected_mask != "None" and self.display_mode in ("GT Only", "Both"):
            mask = self.masks[self.selected_mask]
            self._overlay_mask(mask, self.ax_axial,    slice_axis=2, slice_idx=self.current_axial,    cmap='plasma', alpha=0.6)
            self._overlay_mask(mask, self.ax_sagittal, slice_axis=0, slice_idx=self.current_sagittal, cmap='plasma', alpha=0.6)
            self._overlay_mask(mask, self.ax_coronal,  slice_axis=1, slice_idx=self.current_coronal,  cmap='plasma', alpha=0.6)

        # Overlay – predicted -------------------------------------------
        if self.selected_mask in self.pred_masks and self.display_mode in ("Pred Only", "Both"):
            pmask = self.pred_masks[self.selected_mask]
            self._overlay_mask(pmask, self.ax_axial,    2, self.current_axial,    cmap='autumn', alpha=0.8)
            self._overlay_mask(pmask, self.ax_sagittal, 0, self.current_sagittal, cmap='autumn', alpha=0.8)
            self._overlay_mask(pmask, self.ax_coronal,  1, self.current_coronal,  cmap='autumn', alpha=0.8)

        # Titles & cross‑hairs -------------------------------------------
        mask_tag = f" GT:{self.selected_mask}" if self.selected_mask != "None" else ""
        pred_tag = " +Pred" if (self.display_mode in ("Pred Only", "Both") and self.selected_mask in self.pred_masks) else ""
        self.ax_axial.set_title(f"Axial {mask_tag}{pred_tag} – z={self.current_axial}")
        self.ax_sagittal.set_title(f"Sagittal {mask_tag}{pred_tag} – x={self.current_sagittal}")
        self.ax_coronal.set_title(f"Coronal {mask_tag}{pred_tag} – y={self.current_coronal}")

        self.ax_axial.axhline(y=self.current_coronal, color='red',   lw=0.5, alpha=0.7)
        self.ax_axial.axvline(x=self.current_sagittal, color='green', lw=0.5, alpha=0.7)
        self.ax_sagittal.axhline(y=self.current_axial, color='blue',  lw=0.5, alpha=0.7)
        self.ax_sagittal.axvline(x=self.current_coronal, color='red', lw=0.5, alpha=0.7)
        self.ax_coronal.axhline(y=self.current_axial, color='blue',  lw=0.5, alpha=0.7)
        self.ax_coronal.axvline(x=self.current_sagittal, color='green', lw=0.5, alpha=0.7)

        self.fig.canvas.draw_idle()

    # Helper – overlay a single slice of a 3‑D mask ----------------------
    def _overlay_mask(self, mask_data, ax, slice_axis: int, slice_idx: int, *, cmap: str, alpha: float):
        # Extract slice
        if slice_axis == 0:
            sl = mask_data[slice_idx, :, :]
        elif slice_axis == 1:
            sl = mask_data[:, slice_idx, :]
        else:  # 2
            sl = mask_data[:, :, slice_idx]
        sl = np.ma.masked_where(sl == 0, sl)
        ax.imshow(sl.T, cmap=cmap, origin='lower', alpha=alpha)

    # ------------------------------------------------------------------
    def show(self):
        plt.show()


# ----------------------------------------------------------------------
# CLI wrapper
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="View NIfTI (.nii.gz) files with GT and predicted mask overlays")
    parser.add_argument("subject_dir", type=str, help="Directory with image.nii.gz and masks")
    parser.add_argument("--info-only", action="store_true", help="Print file info and exit")
    args = parser.parse_args()

    try:
        if args.info_only:
            _print_info(args.subject_dir)
        else:
            NIfTIViewer(args.subject_dir).show()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def _print_info(subject_dir):
    p = pathlib.Path(subject_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"Directory not found: {p}")

    img_path = p / "image.nii.gz"
    if not img_path.exists():
        raise FileNotFoundError("image.nii.gz not found")
    img = nib.load(img_path)
    data = img.get_fdata()
    print("Base image:")
    print(f"  shape    : {data.shape}")
    print(f"  dtype    : {data.dtype}")
    print(f"  range    : [{data.min():.2f}, {data.max():.2f}]")

    def _summarise(title, paths):
        paths = list(paths)  # <-- Convert generator to list
        if paths:
            print(f"\n{title} ({len(paths)})")
            for p in sorted(paths):
                name = p.stem.replace("_mask", "").replace("_pred_mask", "").replace(".nii", "")
                d = nib.load(p).get_fdata()
                print(f"  - {name:20} shape {d.shape}  non‑zero: {(d!=0).sum()}")
        else:
            print(f"\n{title}: none found")

    _summarise("GT masks", list(p.glob("*_mask.nii.gz")))
    _summarise("Predicted masks", list(p.glob("*_pred_mask.nii.gz")))


if __name__ == "__main__":
    main()

"""
USAGE:

Example:
python scripts/view_nii.py data/tmp_viewer/s0000
python scripts/view_nii.py data/tmp_viewer/s0000 --info-only

"""