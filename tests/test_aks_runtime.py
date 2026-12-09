import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_ROOT = REPOSITORY_ROOT / "src" / "finetune"
sys.path.insert(0, str(FINETUNE_ROOT))

from train import initialize_distributed_backend, write_run_manifest
from trainer import Trainer


class DistributedRuntimeTests(unittest.TestCase):
    def test_invalid_global_rank_is_rejected_before_process_group_setup(self):
        environment = {
            "RANK": "2",
            "WORLD_SIZE": "2",
            "LOCAL_RANK": "0",
        }

        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "Invalid distributed rank"):
                initialize_distributed_backend()

    def test_run_manifest_records_immutable_runtime_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            data_path = root / "prepared"
            checkpoint_path = root / "base.pt"
            output_path = root / "run-output"
            config_path.write_text("training: {}\n")
            data_path.mkdir()
            checkpoint_path.write_bytes(b"checkpoint")
            output_path.mkdir()

            environment = {
                "RUN_ID": "run-001",
                "TRAINING_IMAGE": "registry.example/train@sha256:abc",
                "DATASET_VERSION": "v1",
                "CHECKPOINT_VERSION": "base-v1",
                "GIT_COMMIT": "0123456789abcdef",
            }
            with patch.dict(os.environ, environment, clear=True):
                write_run_manifest(
                    output_path,
                    config_path,
                    data_path,
                    checkpoint_path,
                    16,
                    logging.getLogger("test"),
                )

            manifest = (output_path / "run.json").read_text()
            self.assertIn('"run_id": "run-001"', manifest)
            self.assertIn('"dataset_version": "v1"', manifest)
            self.assertIn('"world_size": 16', manifest)
            self.assertIn('"config_sha256"', manifest)

    def test_single_process_metrics_use_batch_weighted_average(self):
        trainer = object.__new__(Trainer)
        trainer.world_size = 1

        result = trainer._reduce_epoch_metrics(
            {"train_total_loss": 9.0, "train_dice_score": 6.0},
            3,
        )

        self.assertEqual(
            result,
            {"train_total_loss": 3.0, "train_dice_score": 2.0},
        )


if __name__ == "__main__":
    unittest.main()
