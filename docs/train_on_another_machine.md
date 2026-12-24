# Train on another computer

The project folder and a Docker image are all you need. Tested on one machine only (this one), so the steps for moving
are written from how the setup works, not from an actual move.

## 1. What the other computer needs

- Linux with an NVIDIA GPU (RTX 20-series or newer) and a recent driver: `nvidia-smi` should show CUDA 13.0 or
  higher, because PyTorch is built for it
- Docker with the compose and buildx plugins
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- About 45 GB of free disk space. The image is 34 GB

Check that Docker can see the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

## 2. Copy the project

The assets are inside the folder, so a plain copy is enough:

```bash
rsync -av --exclude logs --exclude .docker-cache --exclude docker/.env \
  go1_offroad/ user@other-pc:go1_offroad/
```

With Git instead: USD files and checkpoints are stored with Git LFS, so run `git lfs install` on both computers before
pushing or cloning. If the robot is missing in simulation, the USD files are probably LFS placeholders: `git lfs pull`.

## 3. Get the image

**With internet:**

```bash
docker/run.sh build        # downloads nvcr.io/nvidia/isaac-lab:3.0.0, then adds a thin layer
```

**Without internet:** carry the finished image over. The file needs roughly 34 GB or less, depending on compression.

```bash
docker save go1-offroad:latest | zstd -T0 > go1-offroad.tar.zst      # here
zstd -dc go1-offroad.tar.zst | docker load                           # there
```

NVIDIA also publishes smaller images without Isaac Sim. This project does not use Isaac Sim, so one may work through
`GO1_BASE_IMAGE=... docker/run.sh build`. I have not tried it.

## 4. Settings

`docker/run.sh` reads `docker/.env`, which Git ignores:

```bash
WANDB_API_KEY=...          # only if `wandb login` was never run on that computer
# WANDB_MODE=offline       # no internet: upload later with `wandb sync`
```

Files are written with your own user and group ID. If the container then complains that it cannot write to
its home folder (possible when your ID is not 1000), set `GO1_UID=1000` and `GO1_GID=1000` in `docker/.env` and give
that user access: `sudo chown -R 1000:1000 logs .docker-cache`.

## 5. Fit the GPU

The number of robots decides memory use. Start from the table in
[training_and_config.md](training_and_config.md#gpu-memory-and-speed), then check with `nvidia-smi`:

```bash
docker/run.sh smoke
docker/run.sh train env.scene.num_envs=4096
```

With fewer robots, each update sees less data. Raising `agent.num_steps_per_env` (for example 24 → 32) makes up for some
of it. If memory runs out, lower `num_envs` first.

## 6. Continue a run from this computer

Copy the run folder to the same place and resume:

```bash
rsync -av logs/rsl_rl/go1_offroad/<run> user@other-pc:go1_offroad/logs/rsl_rl/go1_offroad/
docker/run.sh resume <run>                  # on the other computer
```

Network weights, optimizer and iteration count continue. The terrain row each robot had reached is not saved, so robots
are spread over all rows again and the curves dip briefly.

## 7. Bring the results back

Everything is in `logs/` on that computer's own disk, never only inside the container:

```bash
rsync -av user@other-pc:go1_offroad/logs/ go1_offroad/logs/
```
