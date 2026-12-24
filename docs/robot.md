# The robot model

Code: `src/go1_offroad/assets/go1.py`, randomization: `conf/randomization/default.yaml`

## What it is

The Go1's shape, masses and joint limits come from Unitree's `go1_description` URDF, the same numbers your
`unitree_go1_ros` repository uses. `tools/clean_go1_urdf.py` strips what training does not need, and Isaac Lab converts
the result to USD. The display meshes are light copies (`meshes_light/`, 92k instead of 828k triangles and 1.7 instead of 16.6 MB, made by
`tools/decimate_go1_meshes.py`); they are only drawn in videos, as collision uses boxes, cylinders and spheres. To
rebuild the USD:

```bash
docker/run.sh exec /workspace/isaaclab/isaaclab.sh -p /workspace/isaaclab/scripts/tools/convert_urdf.py assets_src/robots/go1/urdf/go1.urdf \
  src/go1_offroad/assets/data/robots/go1 --joint_stiffness 0 --joint_damping 0 --joint_target_type position
```

| Quantity | Value |
|---|---|
| Total mass | 13.10 kg, of which the trunk with hip rotors is 5.56 kg |
| Torque limit | hip and thigh 23.7 Nm, calf 35.55 Nm |
| Speed limit | hip and thigh 30.1 rad/s, calf 20.06 rad/s |
| Default pose | hip ±0.1, front thigh 0.8, rear thigh 1.0, calf −1.5 rad |

## Motors

The policy outputs a target angle for each joint. The motor turns it into torque:

```
torque = kp · (target − angle) − kd · speed        kp = 25, kd = 0.5
```

The Go1's motor boards run this same formula, so the real robot can use the trained gains directly. The simulated motor
(`DCMotorCfg`) also gets weaker as it spins faster, like a real one. Newton does not enforce the speed limit itself:
the motor just runs out of torque near it.

Why such soft gains? A soft leg gives way when it hits a bump, which helps on rough ground. The policy learns to aim
past the pose it wants, so that the resulting error produces enough torque.

You chose this model over an actuator network. A network trained on real motor data can copy delays and friction, but
the available one was recorded on a particular robot and simulator. The randomization below covers that gap instead.

## Randomization

No two robots in the simulation are the same, so the policy cannot rely on exact numbers. It has to cope with a range
that hopefully includes your robot.

| What | Range | When | Where the range comes from |
|---|---|---|---|
| Trunk mass | −1 to +1 kg | once per robot | for URDF errors. Was −1 to +3 kg (Unitree's Go2 task) before the payload below existed |
| Payload on the back | 0 to 4 kg, 8 to 16 cm above the trunk centre, ±10 cm x, ±4 cm y | once per robot | power bank, Jetson Orin Nano, mount, cables. An estimate, weigh yours |
| Leg part masses | ×0.9 to ×1.1 | once per robot | my choice, for small URDF errors |
| Trunk centre of mass | ±5 cm x, ±3 cm y and z | once per robot | my choice, for an off-centre payload |
| Joint friction | 0 to 0.2 Nm | once per robot | my choice around a nominal 0.1 Nm |
| Rotor inertia | 0.005 to 0.015 kg m² | once per robot | my choice around a nominal 0.01 |
| kp and kd | ×0.8 to ×1.2 | every episode | my choice; ±20 % is a common value for legged robots |
| Delay from sensor to motor | 0 to 20 ms | every episode and every 1 to 4 s | my choice. Measure yours on the robot |
| Pushes | up to ±0.5 m/s | every 5 to 10 s | Unitree's Go2 task |

Rows marked "my choice" are reasonable guesses, not measurements. If you measure your robot, narrow them around the
measured value.

**Effect of changing them.** Wider ranges make a policy that is more robust but slower and more cautious. Narrower
ranges track commands better in simulation and break more easily on the real robot.

## Not modelled

- **Battery voltage, motor heating and gear backlash.**

## Payload and delay

**Payload.** `mount_payload` fixes a box to the trunk and changes mass, centre of mass and inertia together. A box on
top raises the centre of mass, which makes the robot easier to tip. Adding weight alone would miss that. Test: a 3 kg
box raised the weight on the feet from 13.1 to 16.1 kg.

**Delay.** The motors (`DelayedDCMotorCfg`) receive each target 0 to 4 physics steps of 5 ms late. Sensor, network and
motor bus delays only matter as a sum, so one delay stands for all. It runs inside Newton's motor model, because Isaac
Lab executes the four physics steps of a control step in one call, so an action term cannot act in between.

Policy of iteration 2950, trained without either, on unseen hard ground (seed 1042, 4,096 robots):

| Load, delay | Fell | Fell, hardest row | Velocity error | Turn rate error |
|---|---|---|---|---|
| none | 0.2 % | 1.4 % | 0.107 m/s | 0.080 rad/s |
| 3 kg | 0.3 % | 3.1 % | 0.113 m/s | 0.087 rad/s |
| 10 ms | 0.2 % | 1.2 % | 0.113 m/s | 0.094 rad/s |
| 20 ms | 0.7 % | 3.1 % | 0.135 m/s | 0.132 rad/s |
| 3 kg and 20 ms | 1.4 % | 6.7 % | 0.142 m/s | 0.143 rad/s |
