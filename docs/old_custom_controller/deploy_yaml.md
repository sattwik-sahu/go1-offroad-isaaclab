# Connect any policy: `deploy.yaml`

`unitree_go1_ros` runs a policy without knowing it. Each policy is a folder:

```
policies/my_paper/
├── <name>.yaml, .onnx, .safetensors     what LEAPP exports. Never edit these
└── deploy.yaml                          how its inputs and outputs connect to the robot. You write this
```

Nobody edits or rebuilds the ROS repo. An ordinary walking policy from Isaac Lab needs **no** `deploy.yaml` at all.

## How it decides

LEAPP writes into the bundle what each input and output means, for example `state/joint/position` with the names of the
joints. The controller goes through every one of them:

1. Is there an entry in `deploy.yaml`, by the tensor's name or its kind? Use that.
2. Is the meaning known? Connect it by itself (table below).
3. Neither? **Refuse to start**, list everything that is missing, and show an example entry.

| Connected by itself | To |
|---|---|
| `state/joint/position`, `velocity`, `effort` | motor sensors, matched by joint name |
| `state/body/rotation`, `state/body/angular_velocity` | IMU |
| `command/body/velocity` (3 values) | topic `cmd_vel`, limited to ±1.0, ±0.5 m/s, ±1.0 rad/s |
| `target/joint/position`, `velocity`, `effort`, `kp`, `kd` | motors, matched by joint name |
| history, recurrent state, last action, data between several networks | inside the controller |

The log prints the result, one line per connection. **Read it before every first run of a policy:**

```
Policy connected (/policies/my_paper/deploy.yaml):
  depth [1, 1, 58, 87] (state/camera/depth)  <-  image 58x87 from /camera/depth/image_rect_raw
  feet [1, 4]  <-  robot: FL_foot/force.z ... RR_foot/force.z
  torque [1, 12] (target/joint/effort)  ->  effort of 12 joints
```

## Inputs

Every input takes one source.

**From the robot** (read at 500 Hz, no delay):

```yaml
inputs:
  feet: {interfaces: [FL_foot/force.z, FR_foot/force.z, RL_foot/force.z, RR_foot/force.z]}
  torques: {interfaces: "{joint}/effort"}          # {joint}: every joint name in the bundle, in its order
  acceleration: {interfaces: [imu_sensor/linear_acceleration.x, imu_sensor/linear_acceleration.y, imu_sensor/linear_acceleration.z]}
```

The Go1 driver offers `<joint>/position`, `velocity`, `effort`; `imu_sensor/orientation.*`, `angular_velocity.*`,
`linear_acceleration.*` (includes gravity); `<leg>_foot/force.z` (raw reading, not newtons).

**From a ROS topic of any message type:**

```yaml
inputs:
  body_height: {topic: /height_cmd, type: std_msgs/msg/Float32, fields: [data], default: 0.3}
  base_lin_vel: {topic: /odom, type: nav_msgs/msg/Odometry, fields: [twist.twist.linear.x, twist.twist.linear.y, twist.twist.linear.z], on_timeout: damp}
  scan: {topic: /scan, type: sensor_msgs/msg/LaserScan, fields: [ranges], max: 5.0, on_timeout: damp}
```

`fields` are paths into the message, as `ros2 interface show` prints them. A path to a list gives all its values, and
`position[3]` one of them. Without `type` and `fields`, the topic is a `Float32MultiArray`.

**From a camera:**

```yaml
inputs:
  depth:
    topic: /camera/depth/image_rect_raw
    image:
      crop: [0, 20, 10, 10]      # pixels to cut off: top, bottom, left, right
      resize: [58, 87]           # height, width. Default: the tensor's size
      interpolation: nearest     # or bilinear
      layout: chw                # order in the tensor: chw or hwc
      color: rgb                 # or bgr. Colour images only
      invalid: 2000              # for pixels without a measurement (depth 0, NaN), in the camera's unit
    min: 0
    max: 2000                    # depth cameras usually send millimetres
    scale: 0.001                 # to metres
    timeout: 0.2
    on_timeout: damp
    reliable: true
```

Supported: `rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`, `mono16`, `16UC1`, `32FC1`. These steps must be the same as in
training. A stack of past images belongs into the exported policy, like any history.

**Lost images.** An image is larger than Linux's network buffer, so pieces get lost. With 640x480 depth at 30 per second
on one PC, 26 arrived with a longest gap of 0.27 s. With `reliable: true` all 30 did, longest gap 0.04 s. If nothing
arrives at all, the camera's publisher is "best effort": remove `reliable` and enlarge the buffer on the computer
instead, `sudo sysctl -w net.core.rmem_max=8388608 net.core.rmem_default=8388608`.

Each stop of the policy logs what really arrived: `topic /camera/depth: 30.0 per second, longest gap 0.04 s`. Choose
`timeout` well above that gap.

**A fixed number:** `terrain_type: {constant: [1, 0, 0]}`

| Setting | Meaning | Default |
|---|---|---|
| `limit`, or `min` and `max` | cut off the incoming values, in the message's unit | none |
| `scale`, `offset` | then: value × scale + offset | 1, 0 |
| `timeout` | data older than this is stale [s] | 0.25 |
| `reliable` | `true`: lost pieces are sent again. Use it for images. Needs a publisher that is reliable too | `false` |
| `on_timeout` | `default`: use `default`. `hold`: keep the last value. `damp`: legs go soft, and no start without data | `default` |
| `default` | value before the first message and when stale | 0 |

Use `damp` for everything the robot needs to stay upright. Numbers can be given once for all, as a list, or by name:
`{hip: 0.0, thigh: 0.9}` applies to every element whose name contains the word.

## Outputs

```yaml
outputs:
  actions:                                # an output without a kind
    command: position                     # position | velocity | effort | kp | kd
    joints: [FL_hip_joint, FL_thigh_joint, ...]   # if the bundle has no names
    scale: 0.25                           # value x scale + offset
    offset: {hip: 0.0, thigh: 0.9, calf: -1.8}
    limit: 3.0                            # cut off the result
  gait: {topic: gait_estimate}            # publish as Float32MultiArray
  value: {ignore: true}
```

Joints the policy does not command stay in the start pose.

## The rest

```yaml
gains: {kp: 25, kd: 0.5}                  # needed if the bundle contains no kp / kd
start:
  pose: {hip: 0.0, thigh: 0.9, calf: -1.8}
  tolerance: 0.3                          # refuses to start further away than this [rad]
  blend_time: 1.0                         # fade from that pose to the policy [s]
safety: {max_tilt: 0.9}                   # [rad]
joint_names: {FL_hip: FL_hip_joint}       # name in the policy: name on the robot
inference: {threads: 1}                   # more for large networks, up to the number of free CPU cores
```

Unknown settings are refused, so a typing mistake cannot go unnoticed.

## When a config is not enough: an adapter

Some inputs need real computation: point clouds, a height map, a state estimator, a large vision network on the GPU.
Put that into a **separate ROS node in the paper's own repo**. It publishes a `Float32MultiArray`, and one line connects
it:

```yaml
inputs:
  height_scan: {topic: /my_paper/height_scan, timeout: 0.3, on_timeout: damp}
```

The same works for outputs that are not motor commands. So the ROS repo stays unchanged for every paper. The node may
use any language, its own container, and the GPU. Use ROS 2 Jazzy there too, with the same `ROS_DOMAIN_ID` and
`RMW_IMPLEMENTATION`. A slow vision network can
run at 10 Hz there while the walking policy runs at 50 Hz here.

## Limits

- **Networks run on the CPU.** If one is not finished five times in a row when the next step is due, the legs go soft.
  Large vision networks belong into an adapter.
- **Fixed tensor sizes**, ONNX backend, and a rate that divides 500 Hz (50, 100, 125, 250 ...).
- **One policy at a time.** Walking from one policy into another is not possible.
- **The driver limits torque to 20 Nm**, less than the calf motors can do. This matters for torque policies.
- **It cannot check meaning.** A wrong unit, axis direction or field connects without complaint. Sensor axes must be
  the same as in training. That is what the log, the mock run and the hanging test are for.

## Compared with NVIDIA's Isaac ROS Deploy

It reads LEAPP bundles too and has the same idea: a tensor's `kind` decides its connection. We do not use its
software, because its documentation asks for an NVIDIA GPU on a PC (the laptop has none), ROS 2 Lyrical and JetPack 7.2, while
this driver runs on Jazzy. It also needs C++ code for a new kind of input, and its `ros2_control` controller takes neither
cameras nor several networks. Both read LEAPP bundles, but no bundle was tried with both.
