#!/usr/bin/env python3
import nibabel as nib
import argparse
import logging
import pathlib
import zipfile
import numpy as np
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import psutil
import time
import threading

JOINTS = {
    "knee":    ["femur_left", "femur_right", "tibia_left", "tibia_right", "patella_left", "patella_right"],
    "shoulder":["humerus_left", "humerus_right", "scapula_left", "scapula_right", "clavicula_left", "clavicula_right"],
    "hip":     ["femur_left", "femur_right", "hip_left", "hip_right", "sacrum"],
}

# Thread-safe logging lock
log_lock = threading.Lock()

def thread_safe_log(level, message):
    """Thread-safe logging function."""
    with log_lock:
        if level == "info":
            logging.info(message)
        elif level == "warning":
            logging.warning(message)
        elif level == "error":
            logging.error(message)

def save_nifti(img_data, path: pathlib.Path):
    """Helper to save nifti images."""
    nib.save(img_data, path)

def process_subject(args):
    """Process a single subject in parallel."""
    subj, zip_path, out_dir, all_files = args
    thread_id = threading.get_ident()
    
    start_time = time.time()
    thread_safe_log("info", f"[Thread-{thread_id}] Starting subject: {subj}")
    
    local_counts = defaultdict(int)
    out = pathlib.Path(out_dir)
    
    try:
        # Check if the subject has the required CT image
        ct_path = f"{subj}/ct.nii.gz"
        if ct_path not in all_files:
            thread_safe_log("warning", f"[Thread-{thread_id}] Skipping subject {subj}: missing CT image.")
            return subj, local_counts, False, 0

        # Check which individual bones exist for this subject
        subject_bones = []
        for joint, bone_names in JOINTS.items():
            for bone_name in bone_names:
                bone_path = f"{subj}/segmentations/{bone_name}.nii.gz"
                if bone_path in all_files:
                    subject_bones.append((bone_name, bone_path))
                    thread_safe_log("info", f"[Thread-{thread_id}] Subject {subj}: Found bone '{bone_name}'")

        if not subject_bones:
            thread_safe_log("warning", f"[Thread-{thread_id}] Skipping subject {subj}: no relevant bones found.")
            return subj, local_counts, False, 0

        # Create subject-specific output directory
        subject_dir = out / subj
        subject_dir.mkdir(parents=True, exist_ok=True)

        # Extract and process files for this subject
        with tempfile.TemporaryDirectory() as tmpdir:
            # Each thread opens its own zip file handle to avoid conflicts
            with zipfile.ZipFile(zip_path, 'r') as z:
                # Extract CT image once
                z.extract(ct_path, tmpdir)
                ct_nii = nib.load(pathlib.Path(tmpdir) / ct_path)
                
                # Save the CT image in the subject directory
                img_dst = subject_dir / "image.nii.gz"
                save_nifti(ct_nii, img_dst)
                thread_safe_log("info", f"[Thread-{thread_id}] Subject {subj}: Saved CT image")
                
                # Process each individual bone
                for bone_name, bone_path in subject_bones:
                    thread_safe_log("info", f"[Thread-{thread_id}] Subject {subj}: Processing bone '{bone_name}'")
                    
                    # Extract bone mask
                    z.extract(bone_path, tmpdir)
                    bone_nii = nib.load(pathlib.Path(tmpdir) / bone_path)
                    bone_data = bone_nii.get_fdata()
                    
                    # Create binary mask
                    bone_mask = (bone_data > 0).astype(np.uint8)
                    
                    # Only save if the mask contains actual data (non-zero values)
                    if np.any(bone_mask):
                        # Save bone mask with descriptive name
                        mask_dst = subject_dir / f"{bone_name}_mask.nii.gz"
                        mask_nii = nib.Nifti1Image(bone_mask, ct_nii.affine, ct_nii.header)
                        save_nifti(mask_nii, mask_dst)
                        
                        local_counts[bone_name] += 1
                        thread_safe_log("info", f"[Thread-{thread_id}] Subject {subj}: Saved mask for '{bone_name}' (contains {np.sum(bone_mask)} voxels)")
                    else:
                        thread_safe_log("info", f"[Thread-{thread_id}] Subject {subj}: Skipping empty mask for '{bone_name}'")

        elapsed = time.time() - start_time
        thread_safe_log("info", f"[Thread-{thread_id}] ✓ Subject {subj} completed in {elapsed:.1f}s - saved {len(subject_bones)} masks")
        return subj, local_counts, True, elapsed
        
    except Exception as e:
        thread_safe_log("error", f"[Thread-{thread_id}] ✗ Error processing subject {subj}: {str(e)}")
        return subj, local_counts, False, time.time() - start_time

def main(zip_path, out_dir, max_workers_override=None):
    start_time = time.time()
    
    # System information
    cpu_count = multiprocessing.cpu_count()
    memory_gb = psutil.virtual_memory().total / (1024**3)
    
    logging.info("=" * 60)
    logging.info("PARALLEL DATA EXTRACTION STARTING")
    logging.info("=" * 60)
    logging.info(f"Input zip: {zip_path}")
    logging.info(f"Output directory: {out_dir}")
    logging.info(f"System: {cpu_count} CPU cores, {memory_gb:.1f} GB RAM")
    
    out = pathlib.Path(out_dir)
    out.mkdir(exist_ok=True)

    file_counts = defaultdict(int)
    processed_subjects = 0
    failed_subjects = []
    total_work_time = 0.0

    with zipfile.ZipFile(zip_path, 'r') as z:
        # Find all subject folders in the zip
        all_files = z.namelist()
        subjects = sorted(list(set([f.split('/')[0] for f in all_files if f.endswith('ct.nii.gz')])))
        logging.info(f"Found {len(subjects)} subjects in the zip file")

        # Determine number of workers
        if max_workers_override:
            max_workers = min(max_workers_override, len(subjects)) if subjects else 0
            logging.info(f"Using user-specified max_workers: {max_workers}")
        else:
            # Conservative approach: limit to reasonable threading for I/O operations
            max_workers = min(32, cpu_count, len(subjects)) if subjects else 0
            logging.info(f"Using auto-detected max_workers: {max_workers}")
        
        if max_workers == 0:
            logging.warning("No subjects found or no workers to assign. Exiting.")
            return

        # Prepare arguments for parallel processing
        subject_args = [(subj, zip_path, out_dir, all_files) for subj in subjects]

        logging.info("Starting parallel processing...")
        
        # Process subjects in parallel using threads (optimal for I/O-bound operations)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all jobs
            future_to_subject = {
                executor.submit(process_subject, args): args[0] 
                for args in subject_args
            }
            
            # Track progress
            completed = 0
            total = len(subjects)
            
            # Collect results as they complete
            for future in as_completed(future_to_subject):
                subj = future_to_subject[future]
                completed += 1
                
                try:
                    subj_name, local_counts, success, elapsed_time = future.result()
                    total_work_time += elapsed_time
                    
                    if success:
                        processed_subjects += 1
                        for bone_name, count in local_counts.items():
                            file_counts[bone_name] += count
                    else:
                        failed_subjects.append(subj_name)
                        
                    # Progress update
                    progress = (completed / total) * 100
                    status_char = "✓" if success else "✗"
                    if completed % max(1, total // 20) == 0 or completed == total:
                        logging.info(f"Progress: {completed}/{total} ({progress:.1f}%) - {status_char} {subj_name}")
                        
                except Exception as e:
                    failed_subjects.append(subj)
                    logging.error(f"Exception processing subject {subj}: {str(e)}")

    total_time = time.time() - start_time
    
    # Final summary
    logging.info("=" * 60)
    logging.info("PARALLEL DATA EXTRACTION SUMMARY")
    logging.info("=" * 60)
    logging.info(f"Total wall-clock time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    logging.info(f"Successfully processed: {processed_subjects} of {len(subjects)} subjects")
    logging.info(f"Failed subjects: {len(failed_subjects)}")
    
    if failed_subjects:
        logging.warning(f"Failed subjects list: {failed_subjects[:10]}{'...' if len(failed_subjects) > 10 else ''}")
    
    logging.info("-" * 40)
    for bone_name, count in file_counts.items():
        logging.info(f"'{bone_name}' bone: {count} masks created")
    
    # Calculate total number of subject directories created
    total_masks = sum(file_counts.values())
    logging.info(f"Total: {processed_subjects} subject directories with {total_masks} individual bone masks")
    
    if processed_subjects > 0:
        avg_time_per_subject = total_work_time / len(subjects)
        subjects_per_minute = processed_subjects / (total_time / 60) if total_time > 0 else 0
        avg_masks_per_subject = total_masks / processed_subjects if processed_subjects > 0 else 0
        logging.info(f"Average processing time per subject (core time): {avg_time_per_subject:.1f} seconds")
        logging.info(f"Effective processing rate: {subjects_per_minute:.1f} subjects/minute")
        logging.info(f"Average masks per subject: {avg_masks_per_subject:.1f}")
        
        # Calculate and log the actual speedup
        speedup = total_work_time / total_time if total_time > 0 else 0
        logging.info(f"Total single-thread equivalent work time: {total_work_time/60:.1f} minutes")
        logging.info(f"Parallel execution speedup: {speedup:.1f}x (over sequential execution)")
    
    logging.info("=" * 60)
    
    if processed_subjects > 0 and not failed_subjects:
        logging.info("✓ Parallel extraction completed successfully!")
    elif processed_subjects > 0 and failed_subjects:
        logging.warning("⚠ Parallel extraction completed with some failures.")
    else:
        logging.error("✗ No subjects were processed successfully!")


if __name__=="__main__":
    # Configure logging with better formatting for parallel execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    p = argparse.ArgumentParser(description="Parallel extraction of knee, shoulder, hip data from TotalSegmentator")
    p.add_argument("--zip", type=pathlib.Path, required=True, 
                   help="Path to TotalSegmentator zip file")
    p.add_argument("--out_dir", type=pathlib.Path, required=True,
                   help="Output directory for processed data")
    p.add_argument("--max_workers", type=int, default=None,
                   help="Maximum number of parallel workers (default: auto-detect)")
    
    args = p.parse_args()
    
    # Pass the user-specified max_workers to the main function
    main(args.zip, args.out_dir, args.max_workers)