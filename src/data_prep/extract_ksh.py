'''
***IMPORTANT***
If you can, you the parallel version of this script instead 
to dramatically reduce data processing time

'''

#!/usr/bin/env python3
import nibabel as nib
import argparse
import logging
import pathlib
import zipfile
import numpy as np
import tempfile
from collections import defaultdict


JOINTS = {
    "knee":    ["femur_left", "femur_right", "tibia_left", "tibia_right", "patella_left", "patella_right"],
    "shoulder":["humerus_left", "humerus_right", "scapula_left", "scapula_right", "clavicula_left", "clavicula_right"],
    "hip":     ["femur_left", "femur_right", "hip_left", "hip_right", "sacrum"],
}

def save_nifti(img_data, path: pathlib.Path):
    """Helper to save nifti images."""
    nib.save(img_data, path)

def main(zip_path, out_dir):
    logging.info(f"Starting data extraction from '{zip_path}' to '{out_dir}'")
    out = pathlib.Path(out_dir)
    out.mkdir(exist_ok=True)

    file_counts = defaultdict(int)
    processed_subjects = 0

    with zipfile.ZipFile(zip_path, 'r') as z:
        # Find all subject folders in the zip
        all_files = z.namelist()
        subjects = sorted(list(set([f.split('/')[0] for f in all_files if f.endswith('ct.nii.gz')])))
        logging.info(f"Found {len(subjects)} subjects in the zip file.")

        for subj in subjects:
            logging.info(f"Processing subject: {subj}")
            
            # Check if the subject has the required CT image
            ct_path = f"{subj}/ct.nii.gz"
            if ct_path not in all_files:
                logging.warning(f"Skipping subject {subj}: missing CT image.")
                continue

            # Check which joint-related bones exist for this subject
            subject_bones = {}
            for joint, bone_names in JOINTS.items():
                available_bones = []
                for bone_name in bone_names:
                    bone_path = f"{subj}/segmentations/{bone_name}.nii.gz"
                    if bone_path in all_files:
                        available_bones.append(bone_path)
                
                if available_bones:
                    subject_bones[joint] = available_bones
                    logging.info(f"Found {len(available_bones)} bones for '{joint}' in subject {subj}")

            if not subject_bones:
                logging.warning(f"Skipping subject {subj}: no relevant joint bones found.")
                continue

            # Extract and process files for this subject
            with tempfile.TemporaryDirectory() as tmpdir:
                # Extract CT image
                z.extract(ct_path, tmpdir)
                ct_nii = nib.load(pathlib.Path(tmpdir) / ct_path)
                
                # Process each joint that has bones
                for joint, bone_paths in subject_bones.items():
                    logging.info(f"Creating mask for '{joint}' using {len(bone_paths)} bones")
                    
                    # Create output directory for this joint
                    dst = out / joint
                    dst.mkdir(parents=True, exist_ok=True)
                    
                    # Initialize combined mask with same shape as CT
                    ct_data = ct_nii.get_fdata()
                    combined_mask = np.zeros_like(ct_data, dtype=np.uint8)
                    
                    # Extract and combine all bone masks for this joint
                    for bone_path in bone_paths:
                        z.extract(bone_path, tmpdir)
                        bone_nii = nib.load(pathlib.Path(tmpdir) / bone_path)
                        bone_data = bone_nii.get_fdata()
                        
                        # Add this bone to the combined mask (binary OR operation)
                        combined_mask = np.logical_or(combined_mask, bone_data > 0).astype(np.uint8)
                    
                    # Save CT image and combined mask for this joint
                    subj_name = subj
                    img_dst = dst / f"{subj_name}_image.nii.gz"
                    msk_dst = dst / f"{subj_name}_mask.nii.gz"
                    
                    # Save CT image
                    save_nifti(ct_nii, img_dst)
                    
                    # Save combined mask
                    mask_nii = nib.Nifti1Image(combined_mask, ct_nii.affine, ct_nii.header)
                    save_nifti(mask_nii, msk_dst)
                    
                    file_counts[joint] += 1
                    logging.info(f"Saved image/mask pair for '{joint}' in subject {subj}")

            processed_subjects += 1

    logging.info("--- Data Extraction Summary ---")
    logging.info(f"Successfully processed {processed_subjects} of {len(subjects)} subjects.")
    for joint, count in file_counts.items():
        logging.info(f"Created {count} image/mask pairs for '{joint}'.")
    logging.info("-----------------------------")
    logging.info("Script finished successfully.")


if __name__=="__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    p=argparse.ArgumentParser()
    p.add_argument("--zip",       type=pathlib.Path, required=True)
    p.add_argument("--out_dir",   type=pathlib.Path, required=True)
    args=p.parse_args()
    main(args.zip, args.out_dir)