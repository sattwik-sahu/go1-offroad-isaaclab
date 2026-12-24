# C1-continuous actions

The same project can train different kinds of policy: Isaac Lab builds the task from managers (actions, observations,
rewards, events), and each manager is a list of exchangeable terms. A variant is a second registered task whose
configuration swaps some terms. Here only the action term and one observation differ.

| | `action=position` (original) | `action=acceleration` (C1) |
|---|---|---|
| Task | `Go1Offroad-Locomotion-GO1` | `Go1Offroad-Locomotion-GO1-C1` |
| Network output | target angle offset | target angular acceleration |
| Target per step | default pose + 0.25 × output | integrated twice, see below |
| Continuity of the targets | none: may jump every 20 ms | target and its velocity continuous (C1) |
| Extra observation | none | integrator state (target offset and velocity, 24 numbers) |

```bash
docker/run.sh smoke action=acceleration env.scene.num_envs=1024     # short test
docker/run.sh train action=acceleration experiment=c1_full deadline=2026-12-22T08:00+05:30
```

## The action

Each policy step (`dt` = 20 ms) and joint, in `src/go1_offroad/tasks/locomotion/mdp/actions.py`:

```
a  = clip(30 · output, ±150 rad/s²) − ω² (q − q0) − 2ζω v        ω = 2π · 1 Hz, ζ = 1
v' = clip(v + a·dt, ±12 rad/s)
q' = clip(q + (v + v')/2 · dt, soft joint limits)                 v' = 0 where q' was clipped
```

The motor gets `q'` exactly like before: `tau = 25 (q' − angle) − 0.5 · speed`. One network output can move the target
by at most 150 · 0.02² / 2 = 0.03 rad, against 0.25 rad per unit output for the position policy.

**Why the spring.** With a pure double integrator (`spring_frequency_hz: 0`), an output of zero keeps the target
moving. Random exploration then throws the legs around: in a 1024-robot test the untrained robots fell after 0.4 to
0.8 s, against 1.5 to 2.5 s with position targets. The weak spring pulls the target back to the standing pose, so zero
output means "settle". With it the first 100 iterations follow the position policy closely. It is a choice of
inductive bias; all values are in `conf/action/acceleration.yaml`.

**What it does not do.** The motor still holds each target for 20 ms, in simulation and on the robot. Only the
sequence of targets is smooth, not the signal inside a step. `velocity_target: true` also sends the target velocity,
`tau = kp (q' − angle) + kd (v' − speed)`; your driver supports that interface, but the robot configuration and
NVIDIA's runtime would have to pass it on, so it is off.

## Export and deployment

The integrator memory is stored as LEAPP state, the same mechanism Isaac Lab uses for the history and for its own
smoothing action. The bundle gets two extra state pairs, `joint_pos_target_pos` and `joint_pos_target_vel`, starting
at the standing pose and zero. Outputs are unchanged (`joint_pos`, kp, kd), so the robot setup needs no change. Checked
on a test checkpoint: LEAPP's replay against PyTorch passes, and the start values are the standing pose.

## GPU sizing

Total GPU memory with the desktop running (about 1.3 GB of it), 15 iterations, no video, 8 mini-batches:

| Robots | GPU memory | Time per iteration | Steps/s |
|---|---|---|---|
| 40,960 | 17.0 GB | 14.9 s | 66,000 |
| 45,056 | 19.1 GB | 17.5 s | 62,000 |
| 49,152 | out of memory | | |

More robots do not help: the GPU's compute is saturated at about 41k, so each extra robot slows every step. The run
uses 40,960. Two changes keep memory down: the actor sees the integrator state only once instead of in its 10-step
history (474 instead of 690 inputs), and PyTorch uses `expandable_segments` against fragmentation
(`docker/compose.yaml`). The lighter robot meshes (16.6 → 1.7 MB) change nothing here: they are only drawn in the
videos.

Closing the desktop frees about 1.3 GB, not enough for the next step (45,056 robots is already slower). `Ctrl+Alt+F3`
only switches to a text console; the desktop keeps its memory. To really stop it:
`sudo systemctl isolate multi-user.target` (this also ends remote-desktop sessions; SSH keeps working), and back with
`sudo systemctl isolate graphical.target`.

## Overnight run

`tools/night_run.sh`, started by a systemd user timer, stops the `anytraverse-sim` containers, waits up to 30 minutes
for GPU memory, takes as many robots as fit (at most 40,960), and retries with fewer if the run dies in its first 15
minutes. Training ends with the first iteration after the `deadline`, which is saved and uploaded. Its log:
`logs/night_run_<date>.log`; training itself: `docker/run.sh logs`.

## Did it get smoother?

To be answered by the overnight run (W&B `c1_full`) against the position runs: `action_rate`, joint acceleration,
torque and energy terms, the videos, and on the robot with `scripts/rosbag_analysis` (jerk, joint acceleration).
The comparison is not clean: the earlier position run changed its settings while training.
