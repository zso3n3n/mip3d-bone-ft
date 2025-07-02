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
from matplotlib.widgets import Slider


class NIfTIViewer:
    def __init__(self, nifti_path):
        """Initialize the NIfTI viewer with a file path."""
        self.nifti_path = pathlib.Path(nifti_path)
        if not self.nifti_path.exists():
            raise FileNotFoundError(f"File not found: {self.nifti_path}")
        
        # Load the NIfTI file
        print(f"Loading NIfTI file: {self.nifti_path}")
        self.nifti_img = nib.load(self.nifti_path)
        self.data = self.nifti_img.get_fdata()
        
        # Get data properties
        self.shape = self.data.shape
        print(f"Image shape: {self.shape}")
        print(f"Image affine:\n{self.nifti_img.affine}")
        print(f"Data type: {self.data.dtype}")
        print(f"Data range: [{self.data.min():.2f}, {self.data.max():.2f}]")
        
        # Initialize slice indices
        self.current_axial = self.shape[2] // 2
        self.current_sagittal = self.shape[0] // 2
        self.current_coronal = self.shape[1] // 2
        
        # Setup the plot
        self.setup_plot()
    
    def setup_plot(self):
        """Setup the matplotlib figure and axes."""
        self.fig = plt.figure(figsize=(15, 10))
        self.fig.suptitle(f'NIfTI Viewer: {self.nifti_path.name}', fontsize=16)
        
        # Create subplots for the three views
        self.ax_axial = plt.subplot(2, 3, 1)
        self.ax_sagittal = plt.subplot(2, 3, 2)
        self.ax_coronal = plt.subplot(2, 3, 3)
        
        # Create sliders
        ax_slider_axial = plt.subplot(2, 3, 4)
        ax_slider_sagittal = plt.subplot(2, 3, 5)
        ax_slider_coronal = plt.subplot(2, 3, 6)
        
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
        
        # Get slices
        axial_slice = self.data[:, :, self.current_axial]
        sagittal_slice = self.data[self.current_sagittal, :, :]
        coronal_slice = self.data[:, self.current_coronal, :]
        
        # Display slices
        self.ax_axial.imshow(axial_slice.T, cmap='gray', origin='lower')
        self.ax_axial.set_title(f'Axial (slice {self.current_axial}/{self.shape[2]-1})')
        self.ax_axial.set_xlabel('X')
        self.ax_axial.set_ylabel('Y')
        
        self.ax_sagittal.imshow(sagittal_slice.T, cmap='gray', origin='lower')
        self.ax_sagittal.set_title(f'Sagittal (slice {self.current_sagittal}/{self.shape[0]-1})')
        self.ax_sagittal.set_xlabel('Y')
        self.ax_sagittal.set_ylabel('Z')
        
        self.ax_coronal.imshow(coronal_slice.T, cmap='gray', origin='lower')
        self.ax_coronal.set_title(f'Coronal (slice {self.current_coronal}/{self.shape[1]-1})')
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
    parser = argparse.ArgumentParser(description='View NIfTI (.nii.gz) files')
    parser.add_argument('nifti_file', type=str, help='Path to the NIfTI file')
    parser.add_argument('--info-only', action='store_true', 
                       help='Only display file information without opening viewer')
    
    args = parser.parse_args()
    
    try:
        nifti_path = pathlib.Path(args.nifti_file)
        
        if not nifti_path.exists():
            print(f"Error: File not found: {nifti_path}")
            sys.exit(1)
        
        if args.info_only:
            # Just display file info
            print(f"Loading NIfTI file: {nifti_path}")
            nifti_img = nib.load(nifti_path)
            data = nifti_img.get_fdata()
            
            print(f"File: {nifti_path}")
            print(f"Shape: {data.shape}")
            print(f"Data type: {data.dtype}")
            print(f"Data range: [{data.min():.2f}, {data.max():.2f}]")
            print(f"Affine matrix:\n{nifti_img.affine}")
            print(f"Header:\n{nifti_img.header}")
        else:
            # Open the interactive viewer
            viewer = NIfTIViewer(args.nifti_file)
            viewer.show()
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
python scripts/view_nii.py <relative path to nifti file> [--info-only]

"""