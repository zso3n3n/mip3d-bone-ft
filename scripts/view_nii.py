#!/usr/bin/env python3
"""
NIfTI File Viewer

A simple viewer for .nii.gz files using matplotlib.
Displays axial, sagittal, and coronal slices with interactive navigation.
"""

import argparse
import pathlib

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import RadioButtons, Slider

# ────────────────────────────────────────────────────────────────────────────────
# Helper class
# ────────────────────────────────────────────────────────────────────────────────


class NIfTIViewer:
    """Interactive viewer for a single CT/MR volume with GT & prediction masks."""

    # --------------------------------------------------------------------- init
    def __init__(self, subject_dir: str):
        self.subject_dir = pathlib.Path(subject_dir)
        if not self.subject_dir.is_dir():
            raise FileNotFoundError(self.subject_dir)

        # ---------- load base volume
        self.image_nifti = nib.load(self.subject_dir / "image.nii.gz")
        self.image = self.image_nifti.get_fdata()
        self.shape = self.image.shape  # (H, W, D)

        # ---------- load masks
        self.masks: dict[str, np.ndarray] = {}
        self.pred_masks: dict[str, np.ndarray] = {}
        for p in self.subject_dir.glob("*_mask.nii.gz"):
            if p.name.endswith("_pred_mask.nii.gz"):
                name = p.stem.replace("_pred_mask", "")
                self.pred_masks[name] = nib.load(p).get_fdata()
            else:
                name = p.stem.replace("_mask", "")
                self.masks[name] = nib.load(p).get_fdata()

        # ---------- ui state
        self.bones = ["None"] + sorted({*self.masks, *self.pred_masks})
        self.selected_mask = "None"
        self.display_mode = "GT Only"
        self.z = min(self.shape[2] // 2, self.shape[2] - 1)
        self.x = min(self.shape[0] // 2, self.shape[0] - 1)
        self.y = min(self.shape[1] // 2, self.shape[1] - 1)
        self._tick_artists = {"axial": [], "sagittal": [], "coronal": []}
        # ---------- build figure
        self._setup_plot()
        self._draw()
        self._draw_slice_markers()

    # ---------------------------------------------------------------- private
    def _setup_plot(self):
        self.fig = plt.figure(figsize=(16, 10))
        self.ax_axial = self.fig.add_subplot(2, 4, 1)
        self.ax_sag = self.fig.add_subplot(2, 4, 2)
        self.ax_cor = self.fig.add_subplot(2, 4, 3)

        # bone selector
        ax_radio_bone = self.fig.add_subplot(2, 4, 4)
        ax_radio_bone.set_title("Bone")
        self.radio_bone = RadioButtons(ax_radio_bone, self.bones, active=0)
        self.radio_bone.on_clicked(self._on_select_mask)

        # sliders
        ax_sl_ax = self.fig.add_subplot(2, 4, 5)
        ax_sl_sag = self.fig.add_subplot(2, 4, 6)
        ax_sl_cor = self.fig.add_subplot(2, 4, 7)
        self.sl_ax = Slider(ax_sl_ax, "Axial", 0, self.shape[2] - 1, valinit=self.z, valfmt="%d")
        self.sl_sag = Slider(ax_sl_sag, "Sag", 0, self.shape[0] - 1, valinit=self.x, valfmt="%d")
        self.sl_cor = Slider(ax_sl_cor, "Cor", 0, self.shape[1] - 1, valinit=self.y, valfmt="%d")
        self.sl_ax.on_changed(lambda v: self._update_slice("axial", int(v)))
        self.sl_sag.on_changed(lambda v: self._update_slice("sag", int(v)))
        self.sl_cor.on_changed(lambda v: self._update_slice("cor", int(v)))

        # display mode
        ax_radio_mode = self.fig.add_subplot(2, 4, 8)
        ax_radio_mode.set_title("Mode")
        self.radio_mode = RadioButtons(ax_radio_mode, ["GT Only", "Pred Only", "Both"], active=0)
        self.radio_mode.on_clicked(self._on_select_mode)

        # interactions
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    # ---------------------------------------------------------------- plotting
    def _overlay_mask(self, mask: np.ndarray, axis, plane: int, idx: int, **kwargs):
        if plane == 2:  # axial / z
            sl = mask[:, :, idx]
        elif plane == 0:  # sagittal / x
            sl = mask[idx, :, :].T
        else:  # coronal / y
            sl = mask[:, idx, :]
        axis.imshow(sl, alpha=kwargs.get("alpha", 0.3), cmap=kwargs.get("cmap", "Reds"))

    def _draw(self):
        self.ax_axial.clear(); self.ax_sag.clear(); self.ax_cor.clear()
        self.ax_axial.imshow(self.image[:, :, self.z], cmap="gray"); self.ax_axial.set_title(f"Axial z={self.z}")
        self.ax_sag.imshow(self.image[self.x, :, :].T, cmap="gray"); self.ax_sag.set_title(f"Sagittal x={self.x}")
        self.ax_cor.imshow(self.image[:, self.y, :], cmap="gray"); self.ax_cor.set_title(f"Coronal y={self.y}")

        if self.selected_mask != "None":
            if self.display_mode in ("GT Only", "Both") and self.selected_mask in self.masks:
                m = self.masks[self.selected_mask]
                self._overlay_mask(m, self.ax_axial, 2, self.z, cmap="Purples", alpha=0.4)
                self._overlay_mask(m, self.ax_sag, 0, self.x, cmap="Purples", alpha=0.4)
                self._overlay_mask(m, self.ax_cor, 1, self.y, cmap="Purples", alpha=0.4)
            if self.display_mode in ("Pred Only", "Both") and self.selected_mask in self.pred_masks:
                m = self.pred_masks[self.selected_mask]
                self._overlay_mask(m, self.ax_axial, 2, self.z, cmap="Reds", alpha=0.4)
                self._overlay_mask(m, self.ax_sag, 0, self.x, cmap="Reds", alpha=0.4)
                self._overlay_mask(m, self.ax_cor, 1, self.y, cmap="Reds", alpha=0.4)
        self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- markers
    def _mask_presence(self, m: np.ndarray):
        return (
            np.where(m.any(axis=(0, 1)))[0],
            np.where(m.any(axis=(1, 2)))[0],
            np.where(m.any(axis=(0, 2)))[0],
        )

    def _draw_slice_markers(self):
        # remove previous ticks
        for lst in self._tick_artists.values():
            for art in lst:
                art.remove()
        for k in self._tick_artists:
            self._tick_artists[k] = []

        if self.selected_mask == "None":
            self.fig.canvas.draw_idle(); return

        color = None
        if self.display_mode == "GT Only" and self.selected_mask in self.masks:
            idxs = self._mask_presence(self.masks[self.selected_mask]); color = "purple"
        elif self.display_mode == "Pred Only" and self.selected_mask in self.pred_masks:
            idxs = self._mask_presence(self.pred_masks[self.selected_mask]); color = "red"
        else:
            idxs = ([], [], [])
        for z in idxs[0]:
            self._tick_artists["axial"].append(self.sl_ax.ax.axvline(z, 0.1, 0.9, color=color, lw=1))
        for x in idxs[1]:
            self._tick_artists["sagittal"].append(self.sl_sag.ax.axvline(x, 0.1, 0.9, color=color, lw=1))
        for y in idxs[2]:
            self._tick_artists["coronal"].append(self.sl_cor.ax.axvline(y, 0.1, 0.9, color=color, lw=1))
        self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- callbacks
    def _on_select_mask(self, label):
        self.selected_mask = label
        self._draw_slice_markers(); self._draw()

    def _on_select_mode(self, label):
        self.display_mode = label
        self._draw_slice_markers(); self._draw()

    def _update_slice(self, which: str, val: int):
        if which == "axial":
            self.z = int(np.clip(val, 0, self.shape[2] - 1))
        elif which == "sag":
            self.x = int(np.clip(val, 0, self.shape[0] - 1))
        else:
            self.y = int(np.clip(val, 0, self.shape[1] - 1))
        self._draw()

    # scroll wheel
    def _on_scroll(self, event):
        delta = 1 if event.button == "up" else -1
        if event.inaxes == self.sl_ax.ax:
            self.sl_ax.set_val(np.clip(self.z + delta, 0, self.shape[2] - 1))
        elif event.inaxes == self.sl_sag.ax:
            self.sl_sag.set_val(np.clip(self.x + delta, 0, self.shape[0] - 1))
        elif event.inaxes == self.sl_cor.ax:
            self.sl_cor.set_val(np.clip(self.y + delta, 0, self.shape[1] - 1))

    # arrow keys
    def _on_key(self, event):
        if event.key == "left":
            self.sl_ax.set_val(max(0, self.z - 1))
        elif event.key == "right":
            self.sl_ax.set_val(min(self.shape[2] - 1, self.z + 1))
        elif event.key == "up":
            self.sl_sag.set_val(min(self.shape[0] - 1, self.x + 1))
        elif event.key == "down":
            self.sl_sag.set_val(max(0, self.x - 1))
        elif event.key == "shift+left":
            self.sl_cor.set_val(max(0, self.y - 1))
        elif event.key == "shift+right":
            self.sl_cor.set_val(min(self.shape[1] - 1, self.y + 1))

    # ---------------------------------------------------------------- public
    def show(self):
        """Block until the viewer window is closed."""
        plt.show()

    def print_summary(self):
        print(f"🧠 Image shape: {self.shape} | voxel dtype: {self.image.dtype}")
        print(f"├── GT masks: {len(self.masks)}")
        for k, m in self.masks.items():
            print(f"│   ├─ {k:20s}  Nonzero voxels={int(m.sum()):8,d}, None-zero slices={np.count_nonzero(m.any(axis=(0,1)))}; total voxels={m.size}, total slices={m.shape[2]}")
        print(f"└── Predicted masks: {len(self.pred_masks)}")
        for k, m in self.pred_masks.items():
            print(f"    ├─ {k:20s}  Nonzero voxels={int(m.sum()):8,d}, Non-zero slices={np.count_nonzero(m.any(axis=(0,1)))}; total voxels={m.size}, total slices={m.shape[2]}")



def main():
    parser = argparse.ArgumentParser(description="Tri-planar NIfTI viewer with GT & prediction overlay")
    parser.add_argument("subject_dir", type=str, help="Relative or absolute path to the subject directory")
    parser.add_argument("--info", action="store_true", help="Print mask info and exit (no GUI)")

    args = parser.parse_args()

    viewer = NIfTIViewer(args.subject_dir)
    viewer.print_summary()

    if args.info:
        return

    viewer.show()


if __name__ == "__main__":  # pragma: no cover
    main()


"""
USAGE:

Example:
python scripts/view_nii.py <relative path>
python scripts/view_nii.py <relative path> --info-only

"""