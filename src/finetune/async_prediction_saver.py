import threading
import queue
import logging
import time
import shutil
import os
import numpy as np
import nibabel as nib
import scipy.ndimage
from pathlib import Path
from typing import Dict, Any, Optional
from collections import defaultdict


class AsyncPredictionSaver:
    """
    Thread-safe async prediction saver using a queue-based approach.
    Prevents race conditions and training blocking during prediction saves.
    """

    def __init__(self, predictions_dir: Path, config: Dict[str, Any], logger: logging.Logger, queue_size: int=10):
        self.predictions_dir = predictions_dir
        self.config = config
        self.logger = logger
        self.mask_threshold = config['inference'].get('mask_threshold', 0.5)
        
        
        # Queue for prediction save tasks
        self.save_queue = queue.Queue(maxsize=queue_size)
        self.worker_thread = None
        self.shutdown_event = threading.Event()
        self.active_saves = threading.Event()
        
        # Thread-safe logging
        self._log_lock = threading.Lock()
        
    def start_worker(self):
        """Start the background worker thread."""
        if self.worker_thread is None or not self.worker_thread.is_alive():
            self.shutdown_event.clear()
            self.worker_thread = threading.Thread(
                target=self._worker_loop,
                name="PredictionSaver",
                daemon=False  # Ensure proper shutdown
            )
            self.worker_thread.start()
            self._thread_safe_log("Async prediction saver worker started")
    
    def stop_worker(self, timeout: float = 30.0):
        """Stop the worker thread gracefully."""
        if self.worker_thread and self.worker_thread.is_alive():
            # Signal shutdown and add sentinel value
            self.shutdown_event.set()
            try:
                self.save_queue.put(None, timeout=1.0)  # Sentinel to wake up worker
            except queue.Full:
                self._thread_safe_log("Queue full during shutdown, worker will timeout")
            
            # Wait for worker to finish
            self.worker_thread.join(timeout=timeout)
            
            if self.worker_thread.is_alive():
                self._thread_safe_log("Warning: Worker thread did not shutdown cleanly")
            else:
                self._thread_safe_log("Async prediction saver worker stopped")
    
    def queue_prediction_save(self, epoch: int, prediction_data: Dict[str, Any]) -> bool:
        """
        Queue a prediction save task. Non-blocking.
        
        Args:
            epoch: Training epoch number
            prediction_data: Dict containing all data needed for saving
            
        Returns:
            bool: True if queued successfully, False if queue is full
        """
        save_task = {
            'epoch': epoch,
            'data': prediction_data,
            'timestamp': time.time()
        }
        
        try:
            self.save_queue.put(save_task, block=False)
            self._thread_safe_log(f"Queued prediction save for epoch {epoch}")
            return True
        except queue.Full:
            self._thread_safe_log(f"Warning: Save queue full, skipping prediction save for epoch {epoch}")
            return False
    
    def _worker_loop(self):
        """Main worker loop - processes save tasks from queue."""
        self._thread_safe_log("Prediction saver worker started")
        
        while not self.shutdown_event.is_set():
            try:
                # Get task with timeout to check shutdown periodically
                task = self.save_queue.get(timeout=1.0)
                
                # Check for sentinel value (shutdown signal)
                if task is None:
                    break
                
                # Set active flag
                self.active_saves.set()
                
                # Process the save task
                start_time = time.time()
                self._process_save_task(task)
                duration = time.time() - start_time
                
                self._thread_safe_log(f"Saved predictions for epoch {task['epoch']} in {duration:.2f}s")
                
                # Mark task as done
                self.save_queue.task_done()
                
            except queue.Empty:
                # Timeout - continue loop to check shutdown
                continue
            except Exception as e:
                self._thread_safe_log(f"Error in prediction saver worker: {e}")
                try:
                    self.save_queue.task_done()
                except:
                    pass
            finally:
                # Clear active flag if queue is empty
                if self.save_queue.empty():
                    self.active_saves.clear()
        
        # Process any remaining tasks during shutdown
        while not self.save_queue.empty():
            try:
                task = self.save_queue.get_nowait()
                if task is not None:
                    self._process_save_task(task)
                    self.save_queue.task_done()
            except queue.Empty:
                break
            except Exception as e:
                self._thread_safe_log(f"Error processing remaining task during shutdown: {e}")
        
        self.active_saves.clear()
        self._thread_safe_log("Prediction saver worker finished")
    
    def _process_save_task(self, task: Dict[str, Any]):
        """Process a single save task."""
        epoch = task['epoch']
        data = task['data']
        
        out_dir = self.predictions_dir / f"epoch_{epoch}"
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy original images
        for subj, img_path in data['subject_image_paths'].items():
            if img_path and os.path.exists(img_path):
                subj_dir = out_dir / subj
                subj_dir.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy(img_path, str(subj_dir / "image.nii.gz"))
                except Exception as e:
                    self._thread_safe_log(f"Failed to copy image for {subj}: {e}")
        
        # Save prediction masks
        for (subj, bone), pred_vol in data['subject_pred_masks'].items():
            subj_dir = out_dir / subj
            subj_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy original GT mask
            orig_mask_path = data['subject_mask_paths'].get(subj, {}).get(bone)
            if orig_mask_path and os.path.exists(orig_mask_path):
                try:
                    shutil.copy(orig_mask_path, str(subj_dir / f"{bone}_mask.nii.gz"))
                    orig_mask_nii = nib.load(orig_mask_path)
                    orig_shape = orig_mask_nii.shape
                    orig_affine = orig_mask_nii.affine
                except Exception as e:
                    self._thread_safe_log(f"Failed to copy mask for {subj}/{bone}: {e}")
                    orig_shape = pred_vol.shape
                    orig_affine = np.eye(4)
            else:
                orig_shape = pred_vol.shape
                orig_affine = np.eye(4)
            
            # Resample and save prediction
            try:
                pred_resampled = scipy.ndimage.zoom(
                    pred_vol,
                    [orig_shape[0]/pred_vol.shape[0],
                     orig_shape[1]/pred_vol.shape[1],
                     orig_shape[2]/pred_vol.shape[2]],
                    order=0
                )
                
                nib.save(
                    nib.Nifti1Image(pred_resampled, orig_affine),
                    str(subj_dir / f"{bone}_pred_mask.nii.gz")
                )
            except Exception as e:
                self._thread_safe_log(f"Failed to save prediction for {subj}/{bone}: {e}")
    
    def _thread_safe_log(self, message: str):
        """Thread-safe logging."""
        with self._log_lock:
            self.logger.info(f"[AsyncSaver] {message}")
    
    def wait_for_completion(self, timeout: float = 60.0) -> bool:
        """
        Wait for all queued saves to complete.
        
        Returns:
            bool: True if all saves completed, False if timeout
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.save_queue.empty() and not self.active_saves.is_set():
                return True
            time.sleep(0.1)
        return False
    
    def get_queue_size(self) -> int:
        """Get current queue size for monitoring."""
        return self.save_queue.qsize()