# How the robot controller works

**To run it:** [changes in your ROS repo](ros_repo_changes.md) → [laptop over Ethernet](deploy_laptop.md) →
[Jetson Orin Nano](deploy_jetson.md). This page explains what is inside.

Code: `deploy/go1_policy_controller` (C++, ROS 2 Jazzy), image: `deploy/Dockerfile`

**Status:** tested against recorded data, with unit tests for the safety behaviour, and on your driver's mock
hardware. **Never run on a real robot.** Your driver is also marked untested on hardware, so test the driver alone first.

## How it fits together

```
/go1/cmd_vel ──► policy_controller ──► position, kp, kd (12 joints) ──► Go1LowLevelHardware ──► robot
                      ▲                                                        │
                      └──────────── joint angles and speeds, IMU ◄─────────────┘
```

Your `controller_manager` runs at 500 Hz. The controller is a plugin inside it, so nothing travels over ROS topics
between sensor and motor. Every 10th cycle (50 Hz) it hands the sensor values to a
second thread, which runs the network. So a slow network never delays the motor loop. In between it holds the target, as
in training. It is not tied to this policy: [deploy_yaml.md](deploy_yaml.md).

The controller is an ordinary package in `unitree_go1_ros/src`, added in [ros_repo_changes.md](ros_repo_changes.md). Its
`robot.launch.py` starts your `go1_low.launch.py` and loads the controller into the same controller manager.

Two details matter:
- It claims position, speed, torque, `kp` and `kd` of every joint, also those a policy does not use. Otherwise your
  driver would fill in its own gains of 80 and 3, far stiffer than in training.
- The policy reads joints in the order FL, FR, RL, RR but writes them as FR, FL, RR, RL. The controller matches them
  by name, from the names in the LEAPP file.

## Safety behaviour

| Situation | Reaction |
|---|---|
| Robot is not standing, or is tilted, or required camera data is missing, at the start | refuses to start, and `policy start` gives the robot back to `stand_controller` |
| A topic marked `on_timeout: damp` stops | damping |
| An input or output is not connected | refuses to load and lists what is missing |
| Start | fades from the standing pose and gains to the policy within 1 s |
| No new `cmd_vel` for 0.25 s | command becomes zero, robot stops walking |
| Command beyond the trained range | limited to ±1.0, ±0.5 m/s, ±1.0 rad/s |
| Tilt above 0.9 rad, invalid sensor value or output, network still busy 5 times in a row when the next step was due | damping, until deactivated and activated again |
| Deactivated | damping |

Damping means the legs give way slowly and the robot sinks down. It does not hold its position. The limits are in
`deploy/go1_policy_controller/config/policy_controller.yaml`.

## Build and test without a robot

```bash
(cd deploy && docker compose build policy)        # test image of this project, has the unit tests

BUNDLE=$PWD/deploy/policies/payload_3800
docker run --rm --network none -v $BUNDLE:/policy:ro \
  -e GO1_POLICY_BUNDLE=/policy/Go1Offroad-Locomotion-GO1.yaml go1_control:policy bash -c \
  '/policy_ws/build/go1_policy_controller/test_leapp_policy &&
   /policy_ws/build/go1_policy_controller/test_policy_controller'
```

Then practise on mock hardware, see [deploy_laptop.md](deploy_laptop.md#2-rehearse-without-the-robot).

## Tools in the package

| | |
|---|---|
| `policy start`, `policy stop` | take over from `stand_controller`; release all controllers |
| `policy guard` | stop button: connected in advance, any key stops the policy. 4 ms from key to confirmation on mock hardware |
| `measure_delay` | time from command to torque, robot hanging |
| `compose.yaml` there | profiles `mock` (no network) and `policy` (robot) |

## If it behaves badly

| You see | Look at |
|---|---|
| Falls at once, legs move oddly | joint order or sign, IMU orientation |
| Shakes or buzzes | delay (see [robot.md](../robot.md#not-modelled)), joint speed noise, stronger `action_rate` |
| Sags or is too stiff | were kp and kd claimed? `ros2 control list_hardware_interfaces` |
| Drifts sideways | off-centre payload, widen the `trunk_com` range and train again |
| Damping for no visible reason | the controller writes the reason to the log |
