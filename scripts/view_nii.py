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
import glob
import os


class NIfTIViewer:
    def __init__(self, subject_dir):
        """Initialize the NIfTI viewer with a subject directory path."""
        self.subject_dir = pathlib.Path(subject_dir)
        if not self.subject_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.subject_dir}")
        
        # Find the base image file
        self.image_path = self.subject_dir / "image.nii.gz"
        if not self.image_path.exists():
            raise FileNotFoundError(f"Base image not found: {self.image_path}")
        
        # Find all mask files
        self.mask_paths = list(self.subject_dir.glob("*_mask.nii.gz"))
        if not self.mask_paths:
            raise FileNotFoundError(f"No mask files found in: {self.subject_dir}")
        
        # Sort mask paths for consistent ordering
        self.mask_paths.sort()
        
        # Load the base image
        print(f"Loading base image: {self.image_path}")
        self.image_nifti = nib.load(self.image_path)
        self.image_data = self.image_nifti.get_fdata()
        
        # Get data properties
        self.shape = self.image_data.shape
        print(f"Image shape: {self.shape}")
        print(f"Image affine:\n{self.image_nifti.affine}")
        print(f"Data type: {self.image_data.dtype}")
        print(f"Data range: [{self.image_data.min():.2f}, {self.image_data.max():.2f}]")
        
        # Load all masks
        self.masks = {}
        self.mask_names = ["None"]  # Option to show no mask
        
        for mask_path in self.mask_paths:
            mask_name = mask_path.stem.replace("_mask", "").replace(".nii", "")
            print(f"Loading mask: {mask_name}")
            mask_nifti = nib.load(mask_path)
            mask_data = mask_nifti.get_fdata()
            
            # Ensure mask has same shape as image
            if mask_data.shape != self.image_data.shape:
                print(f"Warning: Mask {mask_name} shape {mask_data.shape} doesn't match image shape {self.image_data.shape}")
            
            self.masks[mask_name] = mask_data
            self.mask_names.append(mask_name)
        
        print(f"Available masks: {self.mask_names[1:]}")  # Skip "None"
        
        # Initialize slice indices
        self.current_axial = self.shape[2] // 2
        self.current_sagittal = self.shape[0] // 2
        self.current_coronal = self.shape[1] // 2
        
        # Initialize selected mask
        self.selected_mask = "None"
        
        # Setup the plot
        self.setup_plot()
    
    def setup_plot(self):
        """Setup the matplotlib figure and axes."""
        self.fig = plt.figure(figsize=(18, 12))
        self.fig.suptitle(f'NIfTI Viewer: {self.subject_dir.name}', fontsize=16)
        
        # Create subplots for the three views
        self.ax_axial = plt.subplot(2, 4, 1)
        self.ax_sagittal = plt.subplot(2, 4, 2)
        self.ax_coronal = plt.subplot(2, 4, 3)
        
        # Create sliders
        ax_slider_axial = plt.subplot(2, 4, 5)
        ax_slider_sagittal = plt.subplot(2, 4, 6)
        ax_slider_coronal = plt.subplot(2, 4, 7)
        
        # Create radio buttons for mask selection
        ax_radio = plt.subplot(2, 4, 4)
        ax_radio.set_title('Select Mask Overlay')
        self.radio_buttons = RadioButtons(ax_radio, self.mask_names, active=0)
        self.radio_buttons.on_clicked(self.select_mask)
        
        # Increase font size of radio button labels
        for label in self.radio_buttons.labels:
            label.set_fontsize(16)
        
        self.slider_axial = Slider(
            ax_slider_axial, 'Axial', 0, self.shape[2] - 1, 
            valinit=self.current_axial, valfmt='%d'
        )
        self.slider_sagittal = Slider(
            ax_slider_sagittal, 'Sagittal', 0, self.shape[0] - 1, 
            valinit=self.current_sagittal, valfmt='%d'
        )
        self.slider_coronal = Slider(
            ax_slider_coronal, 'Coronal', 0, self.shape[1] - 1, 
            valinit=self.current_coronal, valfmt='%d'
        )
        
        # Connect slider events
        self.slider_axial.on_changed(self.update_axial)
        self.slider_sagittal.on_changed(self.update_sagittal)
        self.slider_coronal.on_changed(self.update_coronal)
        
        # Initial display
        self.update_display()
        
        plt.tight_layout()
    
    def select_mask(self, mask_name):
        """Handle mask selection from radio buttons."""
        self.selected_mask = mask_name
        self.update_display()
    
    def update_axial(self, val):
        """Update axial slice."""
        self.current_axial = int(self.slider_axial.val)
        self.update_display()
    
    def update_sagittal(self, val):
        """Update sagittal slice."""
        self.current_sagittal = int(self.slider_sagittal.val)
        self.update_display()
    
    def update_coronal(self, val):
        """Update coronal slice."""
        self.current_coronal = int(self.slider_coronal.val)
        self.update_display()
    
    def update_display(self):
        """Update all three slice views."""
        # Clear axes
        self.ax_axial.clear()
        self.ax_sagittal.clear()
        self.ax_coronal.clear()
        
        # Get image slices
        axial_slice = self.image_data[:, :, self.current_axial]
        sagittal_slice = self.image_data[self.current_sagittal, :, :]
        coronal_slice = self.image_data[:, self.current_coronal, :]
        
        # Display base image slices
        self.ax_axial.imshow(axial_slice.T, cmap='gray', origin='lower')
        self.ax_sagittal.imshow(sagittal_slice.T, cmap='gray', origin='lower')
        self.ax_coronal.imshow(coronal_slice.T, cmap='gray', origin='lower')
        
        # Overlay mask if selected
        if self.selected_mask != "None" and self.selected_mask in self.masks:
            mask_data = self.masks[self.selected_mask]
            
            # Get mask slices
            mask_axial = mask_data[:, :, self.current_axial]
            mask_sagittal = mask_data[self.current_sagittal, :, :]
            mask_coronal = mask_data[:, self.current_coronal, :]
            
            # Create masked arrays (only show non-zero mask values)
            mask_axial_display = np.ma.masked_where(mask_axial == 0, mask_axial)
            mask_sagittal_display = np.ma.masked_where(mask_sagittal == 0, mask_sagittal)
            mask_coronal_display = np.ma.masked_where(mask_coronal == 0, mask_coronal)
            
            # Overlay masks with transparency
            self.ax_axial.imshow(mask_axial_display.T, cmap='plasma', origin='lower', alpha=0.6)
            self.ax_sagittal.imshow(mask_sagittal_display.T, cmap='plasma', origin='lower', alpha=0.6)
            self.ax_coronal.imshow(mask_coronal_display.T, cmap='plasma', origin='lower', alpha=0.6)
        
        # Set titles with mask information
        mask_info = f" + {self.selected_mask}" if self.selected_mask != "None" else ""
        self.ax_axial.set_title(f'Axial (slice {self.current_axial}/{self.shape[2]-1}){mask_info}')
        self.ax_axial.set_xlabel('X')
        self.ax_axial.set_ylabel('Y')
        
        self.ax_sagittal.set_title(f'Sagittal (slice {self.current_sagittal}/{self.shape[0]-1}){mask_info}')
        self.ax_sagittal.set_xlabel('Y')
        self.ax_sagittal.set_ylabel('Z')
        
        self.ax_coronal.set_title(f'Coronal (slice {self.current_coronal}/{self.shape[1]-1}){mask_info}')
        self.ax_coronal.set_xlabel('X')
        self.ax_coronal.set_ylabel('Z')
        
        # Add crosshairs
        self.ax_axial.axhline(y=self.current_coronal, color='red', linewidth=0.5, alpha=0.7)
        self.ax_axial.axvline(x=self.current_sagittal, color='green', linewidth=0.5, alpha=0.7)
        
        self.ax_sagittal.axhline(y=self.current_axial, color='blue', linewidth=0.5, alpha=0.7)
        self.ax_sagittal.axvline(x=self.current_coronal, color='red', linewidth=0.5, alpha=0.7)
        
        self.ax_coronal.axhline(y=self.current_axial, color='blue', linewidth=0.5, alpha=0.7)
        self.ax_coronal.axvline(x=self.current_sagittal, color='green', linewidth=0.5, alpha=0.7)
        
        self.fig.canvas.draw()
    
    def show(self):
        """Display the viewer."""
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='View NIfTI (.nii.gz) files with mask overlays')
    parser.add_argument('subject_dir', type=str, help='Path to the subject directory containing image.nii.gz and mask files')
    parser.add_argument('--info-only', action='store_true', 
                       help='Only display file information without opening viewer')
    
    args = parser.parse_args()
    
    try:
        subject_dir = pathlib.Path(args.subject_dir)
        
        if not subject_dir.exists():
            print(f"Error: Directory not found: {subject_dir}")
            sys.exit(1)
        
        if not subject_dir.is_dir():
            print(f"Error: Path is not a directory: {subject_dir}")
            sys.exit(1)
        
        image_path = subject_dir / "image.nii.gz"
        if not image_path.exists():
            print(f"Error: Base image not found: {image_path}")
            sys.exit(1)
        
        if args.info_only:
            # Just display file info
            print(f"Loading subject directory: {subject_dir}")
            print(f"Base image: {image_path}")
            
            # Load base image
            nifti_img = nib.load(image_path)
            data = nifti_img.get_fdata()
            
            print(f"\nBase Image Information:")
            print(f"Shape: {data.shape}")
            print(f"Data type: {data.dtype}")
            print(f"Data range: [{data.min():.2f}, {data.max():.2f}]")
            print(f"Affine matrix:\n{nifti_img.affine}")
            print(f"Header:\n{nifti_img.header}")
            
            # Find and display mask info
            mask_paths = list(subject_dir.glob("*_mask.nii.gz"))
            if mask_paths:
                print(f"\nAvailable masks:")
                for mask_path in sorted(mask_paths):
                    mask_name = mask_path.stem.replace("_mask", "").replace(".nii", "")
                    mask_img = nib.load(mask_path)
                    mask_data = mask_img.get_fdata()
                    print(f"  - {mask_name}: shape {mask_data.shape}, range [{mask_data.min():.2f}, {mask_data.max():.2f}]")
            else:
                print("\nNo mask files found.")
        else:
            # Open the interactive viewer
            viewer = NIfTIViewer(args.subject_dir)
            viewer.show()
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
python scripts/view_nii.py <subject_directory_path> [--info-only]

Example:
python scripts/view_nii.py data/tmp_viewer/s0000
python scripts/view_nii.py data/tmp_viewer/s0000 --info-only

"""