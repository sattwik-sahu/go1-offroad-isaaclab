# Guide for whoever works on this project

Read this first, human or AI. Update it when a decision or the status changes.

## Goal

A blind walking policy for the Unitree Go1 on off-road ground, trained in Isaac Lab on Newton, exported with LEAPP, run on
the robot through `unitree_go1_ros`.

## Rules

- Do not change anything outside this folder, and not `unitree_go1_ros`.
- Ask before important design decisions.
- Absolute imports only: `go1_offroad...`
- Keep the task ID, entry points and `tests/test_registration.py` of the project generator.
- Train in Docker. Results must land on the host.
- Every run logs to W&B, tests too. Use at least 18 GB of GPU memory for real training.
- The policy may only see what the robot's driver provides.
- Run the export on a short test run before starting a long one.

## Decisions

| Topic | Decision | By |
|---|---|---|
| Motors | kp 25, kd 0.5 with torque-speed limit, randomized. No actuator network | owner |
| Ground | per-foot friction, rolling, squishiness, bounciness from a blended Voronoi map. No stickiness | owner |
| Policy input | 10 steps of history into a plain network | owner |
| Terrain | rows of rising difficulty | owner |
| Speeds | ±1.0 forward, ±0.5 sideways, ±1.0 rad/s. 25 % of commands backwards | owner |
| Changing commands | wanted by the owner; like a navigation stack: new target every 0.5 to 5 s plus small corrections | Claude chose the numbers |
| Resume | continues the same W&B run | owner |
| Robot | NVIDIA Isaac ROS Deploy on the Jetson Orin Nano, ROS 2 Lyrical, only NVIDIA's documented steps. Replaced the own C++ plugin | owner |
| Config | YAML in `conf/` on top of Isaac Lab's Python configuration | owner |
| Landscape | one continuous map instead of separate patches | Claude |
| Stay-level penalty | −0.5 instead of Unitree's −2.5 | Claude, in the approved plan |
| Curriculum | by velocity reward, not distance | Claude |
| Run size | 40,960 robots, 8 mini-batches, 3,370 iterations | Claude |

## Where things are

| Path | Content |
|---|---|
| `conf/` | settings |
| `scripts/` | `train.py`, `play.py`, `export_policy.py` |
| `src/go1_offroad/assets/` | robot |
| `src/go1_offroad/terrains/` | landscape and ground map |
| `src/go1_offroad/tasks/locomotion/` | observations, rewards, events, task |
| `src/go1_offroad/learning/` | bfloat16 network, config helpers |
| `docker/` | training image and `run.sh` |
| `scripts/rosbag_analysis/` | evaluates recordings of the real robot (`logs/rosbags/`) and writes a PDF report, see its README |
| `deploy/` | exported policies and the files for `unitree_go1_ros`. `go1_policy_controller` and the Docker files are the old plan |

Details: [robot](robot.md) · [terrain and ground](terrain_and_ground.md) ·
[observations and rewards](observations_and_rewards.md) · [training](training_and_config.md) · [export](export.md) ·
[run on the robot](deploy_jetson.md) · [another computer](train_on_another_machine.md) ·
[C1 actions](c1_actions.md) · [tail](tail.md)

## Traps

- `cone="elliptic"` and `solref_mode=0` are needed for correct ground stiffness.
- The contact buffer is shared by all robots and drops contacts silently when full.
- Newton loads visual meshes only with `load_visual_shapes=True`. Without it, videos show arrows but no robots.
- The Newton viewer flips textures vertically and ignores them until the material enables them.
- Isaac Lab passes `slice(None)` instead of indices on a full reset.
- The exporter writes zero gains for Newton motors, see [export](export.md).
- `docker compose build` with another buildx builder downloads the 34 GB base image again. Use `docker/run.sh build`.

## Status, 2026-12-15

- [x] Docker, robot, terrain, task, launcher, videos, W&B, resume
- [x] Export, checked against PyTorch
- [x] Robot controller, tested with recorded data and mock hardware
- [x] Full run: iterations 0-299 test run, 300-850 first commands, 850-900 changing commands, 900-1250 navigation-like commands, 1250-3370 harder ground (W&B `11jzy8z3` from 300)
- [x] Evaluation on unseen terrain: iteration 2950 is best, see `docs/results.md`
- [x] Payload and delay: trained on from iteration 2950, logged as 3400-4100. Iteration 3800 is recommended, see `docs/results.md`
- [ ] bfloat16 compared with float32
- [x] Real robot, 2026-12-19: one recording each named after iteration 2950 and the payload policy, evaluated with `scripts/rosbag_analysis`
- [x] C1 (acceleration) policy: learned poorly (0.34 m/s error at 2,700 iterations), run deleted 2026-12-22
- [ ] Tail study: run started 2026-12-22 08:50, until stopped, see [tail](tail.md)
