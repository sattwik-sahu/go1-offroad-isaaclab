# Training and configuration

## Commands

```bash
docker/run.sh smoke                      # a few minutes, checks that everything works
docker/run.sh train                      # full run, keeps going when you close the terminal
docker/run.sh logs                       # follow it. Ctrl+C stops following, not training
docker/run.sh stop                       # stop cleanly
docker/run.sh resume latest              # continue the newest run, in the same W&B run
docker/run.sh play <run|latest>          # measure and film a policy on new terrain
docker/run.sh export <run|latest>        # make the LEAPP bundle for the robot
docker/run.sh test                       # tests
```

A stop can cost up to `save_interval` iterations (50 in the full run), because checkpoints are written at that interval.

Results go to `logs/rsl_rl/go1_offroad/<time>_<name>/` on the host: checkpoints `model_<iteration>.pt`, `videos/`,
`params/` (every final setting) and `conf.yaml` (your YAML settings).

## Changing settings

`conf/config.yaml` picks one file per group. Each file is commented.

| Group | Sets |
|---|---|
| `terrain` | slopes, bumps, number of difficulty rows |
| `ground` | `mixed` regions, or `uniform` firm ground |
| `randomization` | masses, motor gains, pushes |
| `commands` | speeds the robot learns |
| `rewards` | weight of each reward |
| `ppo` | learning algorithm and networks |
| `logging` | W&B project |
| `video` | `default` or `off` |
| `experiment` | `full` or `smoke`. Loaded last, so it wins |

Override anything on the command line, or add your own YAML file to a group:

```bash
docker/run.sh train ground=uniform seed=1
docker/run.sh train env.rewards.action_rate.weight=-0.15 agent.run_name=smoother
```

`env.*` and `agent.*` go to Isaac Lab's own configuration classes, so every field there can be set. A misspelled name is
an error. The generated command `isaaclab train --rl_library rsl_rl --task Go1Offroad-Locomotion-GO1` still works, but
it ignores `conf/` and may need a larger contact buffer (it tells you).

## W&B

Every run logs to the project `go1_offroad`. The link is in `docker/run.sh logs`. Worth watching:

| Curve | Healthy |
|---|---|
| `Train/mean_reward` | rises. Dips when robots move to harder ground |
| `Metrics/base_velocity/error_vel_xy` | falls |
| `Curriculum/terrain_levels/mean` | rises to about 6. Robots that master row 9 restart on a random row, so 6 means the terrain is mastered |
| `Episode_Termination/trunk_contact`, `tipped_over` | fall towards 0 |
| `Curriculum/ground_report/*` | error and falls on slippery, grippy, firm and soft ground are similar |
| `Policy/mean_std` | shrinks slowly. Near 0 early on means it stopped exploring |
| `Loss/learning_rate` | adjusts itself. Stuck at 1e-5 means updates are too large |
| `video` | 16 robots. Green arrow: commanded velocity, blue arrow: actual |

A clip is recorded right at the start, and others end at 10 %, 20 %, … 100 %. After a resume, the percentages refer to
the remaining part. The filmed patch is in the hardest row. Its colours show the ground type, with a legend in the
picture; they are computed from the same map the physics uses. The limits (for example friction below 0.5 is "slippery")
are in `src/go1_offroad/terrains/video_ground.py`.

A resumed run continues the W&B run of its checkpoint. `wandb_run=new` starts a separate one, `wandb_run=<id>` picks one.

No internet? Put `WANDB_MODE=offline` in `docker/.env` and upload later with `wandb sync`.

## Commands during training

The velocity commands imitate an autonomous navigation stack:

- A new target velocity every 0.5 to 5 s. 25 % go backwards, 75 % forwards, and 10 % of robots are told to stand.
- A quarter of the targets apply at once. The others are approached over up to 1 s.
- Small corrections on top, all the time, mostly in the turn rate.
- Messages arrive 10 to 50 times per second. In between, the last one counts.

The policy sees 0.2 s of history. With commands that rarely change, old and new ones would almost never be mixed in it,
and the policy would hardly practise what happens constantly on a real robot. Settings: `conf/commands/default.yaml`.

In W&B run `11jzy8z3`, commands changed every 10 s until iteration 850, every 1 to 8 s until 900, and as above since
then. Velocity errors before and after these points are not comparable: faster changes are harder to follow.

## PPO in short

Thousands of robots act for 24 steps (0.48 s). The critic estimates how good each situation was. The policy then makes
actions that went better than expected more likely, but never changes much at once. Repeat.

| Setting | Full run | Effect of raising it |
|---|---|---|
| `env.scene.num_envs` | 40960 | better data per update, more memory, longer iterations |
| `num_steps_per_env` | 24 | looks further ahead, more memory |
| `num_mini_batches` | 8 | more and smaller updates from the same data |
| `desired_kl` | 0.01 | bigger policy changes: faster, less stable |
| `entropy_coef` | 0.01 | more exploration, shakier motion |
| `gamma` | 0.99 | cares more about the later future |

## GPU memory and speed

Measured here on an RTX A4500 (20 GB):

| Robots | Training uses | Steps per second |
|---|---|---|
| 2,048 | 2.6 GB | 47,000 * |
| 4,096 | 3.0 GB | 71,000 |
| 8,192 | 4.4 GB | 56,000 * |
| 16,384 | 7.4 GB | 73,000 |
| 24,576 | 11.2 GB | 64,000 |
| 40,960 | 17.3 GB | 71,000 |

\* measured with the older, slower two-substep physics.

The desktop needs another 1.3 GB. **More robots do not make the simulation faster beyond about 16,000.** The GPU is
already fully busy. What the extra memory buys is more varied data in each update.

`train.py` sizes the shared contact buffer for the number of robots. When that buffer overflows, contacts are lost
silently and feet sink into the ground, so look for `insert failures` in the log if you change it.

## bfloat16

Hidden layers of both networks run in bfloat16. The last layer, probabilities and losses stay in float32, since rounding
there would disturb the learning rate control. Physics is always float32.

Expect little from it: learning takes about 5 % of each iteration and simulation the rest. Switch it off with
`agent.actor.bf16=false agent.critic.bf16=false`. A direct comparison with float32 has not been run yet.
