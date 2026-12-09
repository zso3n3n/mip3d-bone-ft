# Container images

Build both images from the repository root. The build script does not perform
Azure or registry login and does not read `.env`.

```bash
./docker/build.sh --acr myregistry --tag 2026-12-09
```

Authenticate to Azure Container Registry separately, then add `--push`:

```bash
./docker/build.sh --acr myregistry --tag 2026-12-09 --push
```

To build one image:

```bash
./docker/build.sh --acr myregistry --target cpu
./docker/build.sh --acr myregistry --target training
```

`--registry` accepts a full registry prefix instead of an ACR name. The default
tag is the current 12-character Git commit. The supported repository and tag
overrides are shown by:

```bash
./docker/build.sh --help
```

## CPU preprocessing image

The preprocessing image contains Python 3.9, NumPy, NiBabel, tqdm, and psutil.
It copies `src/data_prep` to `/app` and runs
`parallel_extract_ksh.py` as an unprivileged UID 10001 process. With no arguments,
it prints command help and exits.

The image bootstraps pinned `uv` and uses it for application dependencies.

```bash
docker run --rm \
  --mount type=bind,src="$PWD/data/input.zip",dst=/data/input.zip,readonly \
  --mount type=bind,src="$PWD/data/output",dst=/output \
  myregistry.azurecr.io/mip3d-bone-data-prep:2026-12-09 \
  --zip /data/input.zip \
  --out_dir /output
```

## CUDA training image

The training image contains:

- Python 3.9
- PyTorch 2.1.0, torchvision 0.16.0, and torchaudio 2.1.0
- CUDA 12.1.1 and the Conda `pytorch-cuda=12.1` runtime
- NCCL and host-compatible InfiniBand user-space libraries
- The pinned dependency set declared in `Dockerfile.training`
- Standalone MLflow tracking
- Detectron2 commit `42121d75e10d9f858f3a91b6a39f5722c02868f0`

It copies `src/finetune` to `/app` and executes `/app/train.py` through `exec` so
termination signals reach the Python process. The runtime UID is 10001. With no
arguments, the image prints command help and exits instead of running an idle
service or health-check process.

Use `micromamba` for the Python, CUDA, and native Conda-channel dependency set.
Use pinned `uv` for Python packages and the pinned Git dependency.

```bash
docker run --rm --gpus all \
  --mount type=bind,src="$PWD/data",dst=/data,readonly \
  --mount type=bind,src="$PWD/checkpoints",dst=/checkpoints,readonly \
  --mount type=bind,src="$PWD/output",dst=/output \
  myregistry.azurecr.io/mip3d-bone-training:2026-12-09 \
  --config /app/config.yaml \
  --data_path /data \
  --checkpoint /checkpoints/model.pt \
  --output_dir /output
```

For multi-node jobs, let the Kubeflow Training Operator provide `RANK`,
`LOCAL_RANK`, and `WORLD_SIZE`; the image does not start a second launcher.
