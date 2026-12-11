import os
import subprocess
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class AksScriptTests(unittest.TestCase):
    def _environment_file(self, directory, worker_replicas=8):
        path = Path(directory) / ".env"
        path.write_text(
            "\n".join(
                [
                    "TENANT_ID=tenant",
                    "SUBSCRIPTION_ID=subscription",
                    "AKS_NAMESPACE=mip3d-bone-ft",
                    "AKS_MANIFEST_VERSION=v1",
                    "ACR_NAME=testacr123",
                    "AKS_IMAGE_REPOSITORY=mip3d/train",
                    "AKS_IMAGE_TAG=test",
                    "AKS_WORKLOAD_IDENTITY_CLIENT_ID=00000000-0000-0000-0000-000000000000",
                    "AKS_WORKLOAD_IDENTITY_SERVICE_ACCOUNT=mip3d-workload",
                    "AKS_PYTORCH_DATA_PATH=/data/prepared",
                    "AKS_PYTORCH_CHECKPOINT_PATH=/data/models/base.pt",
                    "AKS_PYTORCH_OUTPUT_PATH=/data/runs",
                    f"AKS_PYTORCH_WORKER_REPLICAS={worker_replicas}",
                    "AKS_PYTORCH_GPU_COUNT=1",
                    "AKS_PYTORCH_MAX_EPOCHS=1",
                ]
            )
            + "\n"
        )
        return path

    def test_pytorch_job_renders_job_level_worker_target(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = self._environment_file(directory, worker_replicas=16)
            output = Path(directory) / "job.yaml"
            environment = os.environ | {
                "ENV_FILE": str(env_file),
                "AKS_JOB_NAME": "finetune-16",
            }

            subprocess.run(
                [
                    str(REPOSITORY_ROOT / "scripts/aks-render-manifest.sh"),
                    "pytorchjob",
                    str(output),
                ],
                cwd=REPOSITORY_ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

            manifest = output.read_text()
            self.assertIn("replicas: 16", manifest)
            self.assertIn("kueue.x-k8s.io/queue-name: mip3d-training", manifest)
            self.assertIn("serviceAccountName: mip3d-workload", manifest)
            self.assertIn("suspend: true", manifest)

    def test_data_import_targets_cpu_node_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = self._environment_file(directory)
            output = Path(directory) / "data-import.yaml"
            environment = os.environ | {
                "ENV_FILE": str(env_file),
                "AKS_JOB_NAME": "data-import-test",
            }

            subprocess.run(
                [
                    str(REPOSITORY_ROOT / "scripts/aks-render-manifest.sh"),
                    "data-import",
                    str(output),
                ],
                cwd=REPOSITORY_ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

            manifest = output.read_text()
            self.assertIn("mip3d.io/compute-class: cpu", manifest)
            self.assertNotIn("mip3d.io/gpu-placement", manifest)

    def test_pytorch_job_rejects_more_than_four_h100_nodes(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = self._environment_file(directory, worker_replicas=33)
            output = Path(directory) / "job.yaml"
            environment = os.environ | {
                "ENV_FILE": str(env_file),
                "AKS_JOB_NAME": "finetune-33",
            }

            result = subprocess.run(
                [
                    str(REPOSITORY_ROOT / "scripts/aks-render-manifest.sh"),
                    "pytorchjob",
                    str(output),
                ],
                cwd=REPOSITORY_ROOT,
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must not exceed 32 GPUs", result.stderr)


if __name__ == "__main__":
    unittest.main()
