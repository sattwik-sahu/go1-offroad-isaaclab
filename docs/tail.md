# Tail study (simulation only)

Does a tail help the Go1 balance or walk more smoothly? The real robot has none; this is a simulation experiment.

```bash
docker/run.sh train experiment=tail_full          # task Go1Offroad-Locomotion-GO1-Tail, until stopped
```

## The tail

`tools/add_go1_tail.py` writes `assets_src/robots/go1/urdf_tail/go1.urdf`, converted to `robots/go1_tail`.

| | |
|---|---|
| Mount | behind the trunk, 3 cm above its centre, resting 0.3 rad raised |
| Segments | 3 × 0.13 m, 0.6 kg in total, 0.36 kg in the last one (a 2.5 cm ball at the tip) |
| Joints (7) | base: roll ±0.6, pitch −0.5…1.2, yaw ±0.9 rad; then pitch and yaw ±0.9 rad twice |
| Motors | 6 Nm at the base, 3 Nm further out; kp 10/5, kd 0.3/0.15; same delay model as the legs |

The policy controls legs and tail with position targets (19 actions) and sees all 19 joints. Touching the ground with
the tail costs reward like a leg touching it (`tail_contact`, −1 per segment). The penalty for leaving the default pose
covers only the legs, so moving the tail costs only energy, torque and action changes. Limitation: self-collision is
off, so the tail can pass through the rear legs.

## Left-right symmetry

`learning/symmetry.py` mirrors every sample (y → −y) and PPO trains on both. It is on for every task
(`conf/ppo/default.yaml`). Joints turning about x or z flip sign (hips, tail roll and yaw), left and right legs swap.
The maps are built from term and joint names and check that mirroring twice is exact.

It doubles the update batch, so 40,960 robots no longer fit in 20 GB: the tail run uses 32,768 robots and 16
mini-batches (17.7 GB).

## Physics speed (profiled 2026-12-22, 8,192 robots with tail)

`profile=true` prints the time per part of a step; with `+env.sim.physics.use_cuda_graph=false` also per GPU kernel.

| Part of an environment step | Share |
|---|---|
| Physics | ~90% |
| of that: contact solver (dense Newton) | ~45% |
| of that: robot-terrain collision (triangle mesh) | ~42% |
| Observations, rewards, sensors | < 5% |

| Setting tried | Collection time per iteration |
|---|---|
| current | 4.0 s |
| 10 solver iterations, 20 line-search steps | 4.1 s (the solver converges early anyway) |
| parallel line search | 4.1 s |
| contact sensor at 50 Hz, ground update every 40 ms | 4.0 s |
| `njmax` 150 | 4.0 s |
| conjugate-gradient solver | 5.9 s, with solver warnings |

The current settings stay. What would still help changes the physics: a coarser terrain mesh (0.2 m instead of 0.1 m),
contacts without rolling resistance (condim 3), or a 10 ms physics step.

With the tail, collection takes 18.5 s per iteration at 32,768 robots: about 37,000 steps/s against 66,000 without
tail and symmetry at 40,960. The tail adds 7 joints and 3 contact bodies per robot.

## Comparison

To be done: the same settings without tail (`experiment=tail_full action=position`, run name changed), then
compare tracking, falls, body roll and pitch, `action_rate` and energy.
