# go1-offroad-isaaclab

**Training a Unitree Go1 to walk off-road in Isaac Lab.**

This project trains a blind locomotion policy for the Unitree Go1 that performs velocity tracking over uneven
terrain: hills, dips, small bumps, changing slopes, ditches, and ground whose friction, softness, rolling resistance and
bounciness vary from place to place. The policy uses only sensors available on the real robot (joint encoders and an
IMU), is trained with PPO in Isaac Lab 3.0.0 on the Newton physics backend, and can be exported as a LEAPP bundle for
deployment through NVIDIA Isaac ROS Deploy.

> **New here?** Read the [beginner guide](https://github.com/sattwik-sahu/go1-offroad-isaaclab/wiki/Beginner-Guide) on
> the wiki, then follow [Training Go1 Offroad](https://github.com/sattwik-sahu/go1-offroad-isaaclab/wiki/Training-Go1-Offroad).

<video src="docs/media/hero_2950.mp4" controls autoplay muted loop playsinline width="100%"></video>

*Policy at iteration 2950 walking on unseen off-road terrain (seed 1042). Green arrow: commanded velocity. Blue arrow:
actual velocity. Ground colours show the varying surface properties. [Direct video link](docs/media/hero_2950.mp4).*

## Highlights

- **One continuous off-road landscape** built from layered 2D noise (8 m hills, 4 m dips, 2 m undulations and 0.5 m
  bumps), rendered as a height field. There are no seams between difficulty levels.
- **Regional ground properties** on a blended Voronoi map: friction, rolling resistance, squishiness (sink depth) and
  bounciness (damping ratio) change across the terrain and are written into the Newton contact model under each foot.
- **A difficulty curriculum**: 10 terrain rows, from gentle 2° slopes with no bumps to 30° slopes with 25 mm bumps and
  optional ditches. Robots move up or down rows based on how well they track their velocity commands.
- **Sim-to-real randomization**: payload on the back, trunk mass and centre of mass, leg masses, motor gains, joint
  friction and armature, sensor-to-motor delay (0-20 ms) and pushes. The actor only sees noisy, real-sensor inputs; a
  privileged critic sees the simulator's hidden state during training.
- **Navigation-like velocity commands**: changing forward/sideways/turning targets, gradual ramps, small wobble
  corrections, backward commands and standing commands.
- **Complete workflow**: Docker-based training with W&B logging, video recording, evaluation on unseen terrain,
  LEAPP export, deployment configuration for the robot, and ROS 2 bag analysis tools.
- **Configurable from YAML**: every terrain, ground, reward, randomization, command, PPO and logging setting lives in
  `conf/` and can be overridden on the command line.

## Quick start

Requires Linux with an NVIDIA GPU (RTX 20-series or newer; about 18 GB VRAM for the full 40,960-robot run), Docker with
the compose and buildx plugins, the NVIDIA Container Toolkit, and roughly 45 GB of free disk space.

```bash
git lfs install
git clone https://github.com/sattwik-sahu/go1-offroad-isaaclab.git
cd go1-offroad-isaaclab

docker/run.sh build      # build the image once (~34 GB base image)
docker/run.sh smoke      # quick end-to-end check (a few minutes)
docker/run.sh train      # full training run, detached; logs to W&B
docker/run.sh logs       # follow training (Ctrl+C stops following, not training)
docker/run.sh play       # measure and film the newest policy on unseen terrain
docker/run.sh export     # export the newest policy as a LEAPP bundle
```

Add your W&B key to `docker/.env` if `wandb login` has not been run on this machine:

```bash
echo 'WANDB_API_KEY=...' > docker/.env
# No internet? Also set:
# echo 'WANDB_MODE=offline' >> docker/.env
```

For a smaller GPU, pass a lower robot count, for example:

```bash
docker/run.sh smoke
docker/run.sh train env.scene.num_envs=4096
```

You can also train without Docker using only `uv` (no Isaac Sim required):

```bash
uv sync --python 3.12 --extra wandb --extra video --extra leapp
uv run python scripts/train.py experiment=smoke
uv run python scripts/train.py
```

See [Train Without Docker (uv)](https://github.com/sattwik-sahu/go1-offroad-isaaclab/wiki/Train-Without-Docker) for the
full uv workflow. The plain `isaaclab train --rl_library rsl_rl --task Go1Offroad-Locomotion-GO1` command also works,
but it ignores `conf/` and requires a matching contact buffer. See [docs/GUIDE.md](docs/GUIDE.md) for the project's
internal notes and traps.

## What is in the environment

| Part | Description |
|---|---|
| Task | `Go1Offroad-Locomotion-GO1` |
| Robot | Unitree Go1, 12 joints, position targets, `kp = 25`, `kd = 0.5`, 50 Hz policy, 200 Hz physics |
| Terrain | 10 rows × 16 columns of 8 m patches on one continuous height map; slopes 2° to 30°; roughness 0 to 25 mm |
| Ground | Per-region friction 0.2-1.2, rolling resistance 0.1-5 mm, sink depth 1-25 mm, damping ratio 0.3-1.2 |
| Actor input | 45 values × 10-step history (angular velocity, gravity, command, joint positions/velocities, last action) |
| Critic input | Noise-free state plus body velocity, height scan, foot forces, ground properties and randomized dynamics |
| Rewards | Unitree Go2 velocity-tracking weights, adapted for off-road ground |
| Training | RSL-RL PPO, 40,960 robots, 8 mini-batches, 4,100 iterations in the `full` preset |

### Results (simulation)

On unseen harder terrain, the 2,950-iteration policy from the full run had **0.2 % falls**, a **1.7 % fall rate on the
hardest difficulty row** and **0.107 m/s velocity tracking error**. With a payload and delay randomization, iteration
3800 is the recommended checkpoint. Two exported policies are included under `deploy/policies/`:

- `bare_2950` — best without a payload
- `payload_3800` — recommended with a computing payload and motor delay

See [docs/results.md](docs/results.md) for full tables and evaluation details.

[Comparison video: iteration 1250 before the harder terrain vs iteration 2950 after](docs/media/comparison_1250_vs_2950.mp4).

## Documentation

| Where | What |
|---|---|
| [Wiki home](https://github.com/sattwik-sahu/go1-offroad-isaaclab/wiki) | Step-by-step guides: beginner guide, training, uv-only setup, configuration reference, observation space, terrain and ground, other robots, rewards, evaluation/deployment, troubleshooting |
| [docs/GUIDE.md](docs/GUIDE.md) | Project decisions, file map, known traps and status |
| [docs/terrain_and_ground.md](docs/terrain_and_ground.md) | How the landscape and ground properties work |
| [docs/observations_and_rewards.md](docs/observations_and_rewards.md) | Sensors, actions and reward terms |
| [docs/training_and_config.md](docs/training_and_config.md) | Commands, configuration groups, W&B curves and GPU sizing |
| [docs/robot.md](docs/robot.md) | Robot model, motors and randomization ranges |
| [docs/results.md](docs/results.md) | Evaluation numbers |
| [docs/export.md](docs/export.md) | LEAPP export and checks |
| [docs/deploy_jetson.md](docs/deploy_jetson.md) | Running a policy on the robot with NVIDIA Isaac ROS Deploy |
| [docs/train_on_another_machine.md](docs/train_on_another_machine.md) | Moving training to another computer |
| [scripts/rosbag_analysis/README.md](scripts/rosbag_analysis/README.md) | Evaluating ROS 2 recordings from the real robot |

## Repository layout

```text
conf/                  YAML settings: terrain, ground, rewards, commands, randomization, PPO, logging, video, experiments
scripts/               train.py, play.py, export_policy.py, rosbag_analysis/
src/go1_offroad/
  assets/              Go1 configuration and USD files
  terrains/            Continuous landscape generator, ground property map, video coloring
  tasks/locomotion/    Task registration, manager-based environment, actors, rewards, events, ground contact
  learning/            bfloat16 network, symmetry augmentation, config loading, W&B resume, profiling
deploy/                Exported policies, NVIDIA Isaac ROS Deploy config, robot launch files
docker/                Training Dockerfile, compose file and run.sh launcher
assets_src/            Original URDF and meshes used to build the USD assets
docs/                  Detailed project notes
tests/                 Unit and simulation tests
tools/                 Asset conversion and URDF helpers
```

## Configuration in one minute

Everything is overridable on the command line. Examples:

```bash
# Easy baseline: firm, grippy ground everywhere
docker/run.sh train ground=uniform

# Make the terrain gentler
docker/run.sh train env.scene.terrain.terrain_generator.slope_deg=[2.0,15.0]

# Turn ditches on
docker/run.sh train env.scene.terrain.terrain_generator.ditches_per_patch=2.0

# Change a reward weight
docker/run.sh train env.rewards.action_rate.weight=-0.15

# Shorter check run with its own name
docker/run.sh smoke agent.run_name=my_first_test
```

See [conf/config.yaml](conf/config.yaml) for all groups and the wiki for detailed guides.

## Development and tests

```bash
docker/run.sh test                 # run tests inside the training image
uv sync && uv run pytest           # without Docker
uv run pre-commit run --all-files
```

Code comments and docs use absolute imports (`go1_offroad...`). Large USD and checkpoint files use Git LFS, so run
`git lfs install` before cloning or pushing.

## License

BSD-3-Clause for this project; see [LICENSE](LICENSE). Reward code adapted from Unitree's
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) is under Apache-2.0, and the Go1 description and
meshes come from Unitree's `go1_description` (see `assets_src/robots/go1/LICENSE_unitree_ros`).
