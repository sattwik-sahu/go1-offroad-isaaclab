# Observations, actions and rewards

Code: `src/go1_offroad/tasks/locomotion/config/go1/env_cfg.py`, `mdp/`

## What the policy sees

Only what `unitree_go1_ros` provides on the real robot: 45 numbers per step.

| Input | Size | Driver interface | Scale | Training noise |
|---|---|---|---|---|
| Angular velocity | 3 | `imu_sensor/angular_velocity.*` | 0.2 | ±0.2 rad/s |
| Gravity direction | 3 | computed from `imu_sensor/orientation.*` | 1 | ±0.05 |
| Command: forward, sideways, turn | 3 | `cmd_vel` | 1 | none |
| Joint angles, minus default pose | 12 | `<joint>/position` | 1 | ±0.01 rad |
| Joint speeds | 12 | `<joint>/velocity` | 0.05 | ±1.5 rad/s |
| Its own previous output | 12 | kept by the controller | 1 | none |

The last 10 steps (0.2 s) are stacked, giving 450 inputs. From this history the policy can work out things it cannot
measure: how fast it moves, whether feet slip, and whether the ground is soft.

**Left out on purpose:**
- *Body velocity.* The robot has no sensor for it. Many simulation-only examples use it, and they fail on hardware.
- *Foot force sensors.* The Go1's readings are uncalibrated and differ between robots.
- *Accelerometer.* Impacts make it noisy, and simulated impacts differ from real ones.

`tests/test_observations.py` fails if anything else reaches the policy.

## What the critic sees

The critic judges how good a situation is. It exists only during training, so it may see everything: the noise-free
state, body velocity, terrain heights around the robot, foot forces, ground properties under each foot, and the
randomized masses and gains. With better judgement, the policy learns faster. Nothing of this is exported.

## What the policy does

50 times per second it outputs 12 numbers. `target = default pose + 0.25 × output`. The motors follow the target
at kp 25 and kd 0.5, see [robot.md](robot.md).

## Rewards

Weights are from Unitree's official Go2 velocity task
([unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), Apache-2.0). There is no official Go1 task, and
the two robots are similar in size and build.

| Term | Weight | Why |
|---|---|---|
| `track_lin_vel_xy` | +1.5 | follow the commanded velocity |
| `track_ang_vel_z` | +0.75 | follow the commanded turn rate |
| `feet_air_time` | +0.1 | take real steps instead of shuffling |
| `base_lin_vel_z` | −2 | do not bounce |
| `base_ang_vel_xy` | −0.05 | do not rock |
| `flat_orientation` | **−0.5** | stay level. Unitree uses −2.5 |
| `joint_pos` | −0.7 | stay near the default pose, 5 times stronger when standing |
| `joint_pos_limits` | −10 | keep away from the joint stops |
| `action_rate` | −0.1 | smooth motion. The most important term for real motors |
| `joint_torques`, `energy`, `joint_acc`, `joint_vel` | small | save energy, protect gears |
| `air_time_variance` | −1 | all legs share the work |
| `feet_slide` | −0.1 | do not drag feet |
| `undesired_contacts` | −1 | do not touch the ground with hips, thighs or calves |

**The one difference.** Unitree's −2.5 for staying level suits flat floors. On a slope a robot should lean with the
ground, and −2.5 would punish that.

### Tuning guide

Change one weight at a time, then compare the curves in W&B.

| You see | Try |
|---|---|
| Robot stands still and collects its reward safely | raise `track_lin_vel_xy`, or weaken `action_rate` |
| Shaking or buzzing legs | stronger `action_rate` (−0.15), more joint speed noise |
| Feet drag or trip | raise `feet_air_time` |
| Bounces while walking | stronger `base_lin_vel_z` |
| One leg hardly used | stronger `air_time_variance` |

## When an episode ends

After 20 s, when the trunk touches the ground, when the robot tilts more than 57°, or when it leaves the map. Only
trunk contact and tilting count as falls.
