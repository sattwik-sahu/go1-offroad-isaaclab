# Run the policy on the robot with NVIDIA Isaac ROS Deploy

Jetson Orin Nano, JetPack 7.2, ROS 2 Lyrical. The steps follow NVIDIA's documentation, in its order:

1. [Getting started](https://nvidia-isaac-ros.github.io/getting_started/index.html): prepare the Jetson
2. [Bring your own embodiment](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/bring_your_own_embodiment.html): connect the Go1
3. [Bring your own policy](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/bring_your_own_policy.html): connect the policy
4. [AGILE tutorial](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/tutorials/deploy_agile.html): the pattern for launching

NVIDIA's software does the inference and the command blending. You write **no code**: one launch file and two
configuration files, all cut down from NVIDIA's Unitree G1 example.

```
/cmd_vel ─► inference_controller ─► safety_controller ─► your Go1LowLevelHardware ─► motors
                (NVIDIA)                (NVIDIA)                 (your repo)
```

> **Tested on an x86 PC**, with NVIDIA's packages 5.1 for ROS 2 Lyrical on Ubuntu 24.04 and a copy of your repo: your packages
> build without source changes, your motor plugin loads, and the policy runs through NVIDIA's controllers in the exact sequence of
> Part 5, with **simulated motors**.
>
> **Not tested:** the Jetson, the ARM build, NVIDIA's container, the real robot. Walking has been tested only in Isaac Lab.

---

# Part 1: prepare the Jetson

You need an NVMe SSD of 128 GB or more, a USB stick (16 GB), and internet.

**1.1 Install JetPack 7.2.** Follow NVIDIA's
[Orin Nano quick start](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/quick_start.html) and install onto
the **NVMe SSD**. Two points people miss:

- Check the firmware version first. Below 36.0 you need NVIDIA's JetPack 6 update path before this one.
- During the install, press **Y** at the firmware question. It waits only 30 seconds.

Then:

```bash
sudo apt update && sudo apt install nvidia-jetpack
cat /etc/nv_tegra_release        # must say R39
```

Isaac ROS is tested on 7.2 (`R39, REVISION: 2.0`). The Orin Nano page currently installs 7.2.1 (`2.1`).

**1.2 Full speed.** Power mode *MAXN SUPER* in the top bar of the desktop, then `sudo jetson_clocks` (again after every
restart).

**1.3 Docker.** Follow NVIDIA's
[Docker setup for the Orin Nano](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/setup_docker.html).

**1.4 Workspace.**

```bash
mkdir -p ~/workspaces/isaac_ros-dev/src
echo 'export ISAAC_ROS_WS="${ISAAC_ROS_WS:-${HOME}/workspaces/isaac_ros-dev/}"' >> ~/.bashrc
source ~/.bashrc
```

**1.5 Isaac ROS package server and CLI.**

```bash
k="/usr/share/keyrings/nvidia-isaac-ros.gpg"
curl -fsSL https://isaac.download.nvidia.com/isaac-ros/repos.key | sudo gpg --dearmor | sudo tee -a $k > /dev/null
echo "deb [signed-by=$k] https://isaac.download.nvidia.com/isaac-ros/release-5.1 noble-jetpack main" \
  | sudo tee /etc/apt/sources.list.d/nvidia-isaac-ros.list
sudo apt-get update
sudo apt-get install isaac-ros-cli
sudo isaac-ros init docker
```

**1.6 Open the environment.** It downloads NVIDIA's image the first time. Use the same command in every new terminal:

```bash
isaac-ros activate
```

Inside, install NVIDIA's runtime:

```bash
sudo apt-get update
sudo apt-get install -y ros-lyrical-isaac-ros-deploy-ros2-control
```

Packages installed this way are lost when the container is recreated. NVIDIA's page on
[custom image layers](https://nvidia-isaac-ros.github.io/concepts/dev_env/index.html#custom-docker-image-layers) shows how to make
them permanent. Do that once everything works.

---

# Part 2: connect the Go1

Make these changes on your PC, in `unitree_go1_ros`:

```bash
git switch dev/low-level
git switch -c dev/isaac-ros-deploy
```

NVIDIA's five steps:

## 2.1 Package layout: already there

| NVIDIA asks for | You have |
|---|---|
| `<robot>_description` | `go1_description` |
| `<robot>_ros2_control` | `go1_driver` |
| `<robot>_bringup` | `go1_bringup` |

## 2.2 ros2_control interfaces: rename the IMU

Your joints already offer `position`, `velocity`, `effort`, `kp` and `kd`, exactly like the G1. One thing differs: NVIDIA's
runtime looks for an IMU called **`imu`**, yours is called `imu_sensor`.

`src/go1_description/xacro/ros2_control.xacro`, two lines:

```xml
<param name="imu_sensor">imu</param>      <!-- was: imu_sensor -->
...
<sensor name="imu">                       <!-- was: imu_sensor -->
```

`config/params.low.yaml`, one line, so that your existing low-level mode keeps working:

```yaml
    sensor_name: imu                      # was: imu_sensor
```

The topic `imu_sensor_broadcaster/imu` keeps its name.

## 2.3 Target platform: already there

NVIDIA says to add only the platforms you need. Yours is the real robot, and `Go1LowLevelHardware` is the plugin it asks
for. It maps joints to motors by name, as NVIDIA requires.

## 2.4 Controllers and policy groups: three new files

Copy them from this project's [`deploy/unitree_go1_ros_files/`](../deploy/unitree_go1_ros_files):

| File | Goes to | What it is |
|---|---|---|
| `controller_manager.yaml` | `src/go1_bringup/config/` (new folder) | controllers, joints, gains, limits |
| `controller_groups.yaml` | `src/go1_bringup/config/` | which controllers belong to a policy, and its topics |
| `go1_controller_manager.launch.py` | `src/go1_bringup/launch/` | starts everything |

What differs from the G1 files, and why:

| Setting | G1 | Go1 | Why |
|---|---|---|---|
| `update_rate`, `decimation` | 200, 4 | the same | 200 / 4 = 50 Hz, the rate in training. Your low-level mode uses 500 Hz, but NVIDIA's runtime calculates inside the motor loop and needs the 5 ms |
| `kp`, `kd` | 100, 2 | 25, 0.5 | the gains in training |
| joints | 43 | 12 | |
| at launch | policy controllers start at once | all are loaded, none is started | the G1 hangs from a crane, the Go1 lies on the floor and must stand up first |
| `stand_controller` and your 5 manual controllers | – | added | your `stand` command needs all of them to exist |

The velocity limits for an emergency stop (mean 10, single joint 35 rad/s) are the G1's. They are a starting point, not
values measured on a Go1.

Then install the new folder. `src/go1_bringup/CMakeLists.txt`:

```cmake
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
```

And name NVIDIA's package in `src/go1_bringup/package.xml`, next to the other controllers:

```xml
  <exec_depend>isaac_ros_deploy_ros2_control</exec_depend>
```

With this line your Jazzy Docker image can no longer be built **from this branch**, because the package does not exist for
Jazzy. `dev/low-level` stays as it is. Commit and push.

## 2.5 Build on the Jetson

On the Jetson, outside the container:

```bash
cd ${ISAAC_ROS_WS}/src
git clone --recurse-submodules -b dev/isaac-ros-deploy <your repo's address> unitree_go1_ros
cd unitree_go1_ros && git lfs pull
```

Inside (`isaac-ros activate`):

```bash
cd ${ISAAC_ROS_WS}
export UNITREE_SDK_DIR=${ISAAC_ROS_WS}/src/unitree_go1_ros/utils/unitree_legged_sdk
sudo apt-get update
rosdep update && rosdep install --from-paths src/unitree_go1_ros/src --ignore-src -y
colcon build --symlink-install --packages-up-to go1_bringup
source install/setup.bash        # in every terminal
```

`UNITREE_SDK_DIR` is needed because your Dockerfile, which normally sets it, is not used here.

---

# Part 3: connect the policy

**3.1 Export.** Done: `deploy/policies/payload_3800` in this project. Use this one with the power bank and Jetson mounted.
A new checkpoint: `deploy/add_policy.sh <checkpoint.pt> <name>` on the training PC.

Use the folders as they are now. Versions from before 16 December 2026 do **not** run: NVIDIA's runtime accepts only float32
inputs and Isaac Lab exports its history counters as int64. `scripts/export_policy.py` now converts them. The results are identical.

**3.2 Review.** The folder holds the `.yaml`, `.onnx` and `.safetensors` NVIDIA asks for, plus a drawing of the graph (`.png`).

**3.3 Kinds.** Every input and output must be in NVIDIA's
[converter catalog](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/reference/converter_catalog.html). All are:

| Policy | Kind | Comes from / goes to |
|---|---|---|
| angular velocity | `state/body/angular_velocity` | `imu/angular_velocity.*` |
| orientation | `state/body/rotation` | `imu/orientation.*` |
| joint angles, speeds | `state/joint/position`, `state/joint/velocity` | `<joint>/position`, `<joint>/velocity` |
| speed command | `command/body/velocity` | topic `/cmd_vel` |
| joint targets, gains | `target/joint/position`, `kp`, `kd` | the motors, through the safety controller |

**3.4 Runtime.** ROS2 Control LEAPP Runtime: NVIDIA's choice for policies that use only the robot's own sensors.

**3.5 Copy the whole folder** to the Jetson, from the PC:

```bash
rsync -a deploy/policies/payload_3800 <user>@<jetson>:~/workspaces/isaac_ros-dev/policies/
```

You choose the policy at launch, by path. No rebuild.

---

# Part 4: check one layer at a time

NVIDIA's order. The first five checks need **no robot**: `hardware_type:=mock` simulates the motors by copying commands back as
positions. It checks names, files and timing, **not walking**.

```bash
ros2 launch go1_bringup go1_controller_manager.launch.py hardware_type:=mock \
  inference_controller_config_path:=${ISAAC_ROS_WS}/policies/payload_3800/Go1Offroad-Locomotion-GO1.yaml
```

In a second terminal:

| NVIDIA's check | Command | Expect |
|---|---|---|
| 1. Description expands | `xacro src/unitree_go1_ros/src/go1_description/xacro/robot.xacro > /dev/null` | no error |
| 2. Hardware plugin loads | `ros2 control list_hardware_components` | `Go1System`, active |
| 3. State interfaces | `ros2 control list_hardware_interfaces` | 12 joints and `imu/...` |
| 4. A simple controller can move the joints | `ros2 run go1_bringup stand up --namespace ""` | `Done.` |
| 5. The policy group loads | `ros2 control list_controllers` | `safety_controller` and `inference_controller`, inactive |

Then go through steps 5.3 to 5.6 once with the simulated motors, so that you know the commands.

**Check the timing while the policy is on** (blend ratio 1.0), with everything else running that will run on the robot:

```bash
ros2 topic hz /joint_states        # must stay close to 200
```

If it is clearly lower, the policy runs slower than in training. **Do not go to the robot then.** On the test PC it dropped to 165
while a game used the same graphics card, so the Jetson's GPU should not be shared with other heavy work.

**NVIDIA recommends simulation before hardware, and we skip that.** Its way would be a MuJoCo model of the Go1. The policy has
walked in Isaac Lab, but not through this software. So the hanging test below is the first time both move together.
Take it seriously.

---

# Part 5: the robot

## 5.1 Hardware and network

- **Power:** the Orin Nano takes power only through its **round DC socket, 9 to 20 V**, not through USB-C. The power bank
  needs a DC output in that range, or a USB-C "PD trigger" cable for 12 to 20 V with the right plug. Run the Jetson from it for
  30 minutes on the bench first.
- **Load:** trained with 0 to 4 kg, centre 8 to 16 cm above the middle of the trunk, at most 10 cm in front or behind and 4 cm
  to the side. Weigh everything. Fix it rigidly. Keep cables away from the legs.
- **Only one computer may command the motors.**

Network cable from Jetson to robot. On the Jetson, outside the container (`<port>` from `nmcli device`):

```bash
sudo nmcli con add type ethernet ifname <port> con-name go1 \
  ipv4.method manual ipv4.addresses 192.168.123.163/24 ipv4.never-default yes
sudo nmcli con up go1
ping -c 3 192.168.123.10
```

## 5.2 Hang the robot, legs free

Remote: **L2+A**, **L2+B**, **L1+L2+START**. This switches the robot's own walking off. From now on nothing holds it up but your
software.

> **How to stop.** Keep the launch terminal in front of you.
>
> | | |
> |---|---|
> | Ctrl+C in the launch terminal | legs go soft (damping). **This is the emergency stop.** The program needs 5 more seconds to close, the motors do not wait for that |
> | `ros2 param set /safety_controller blend_ratio 0.0` | policy off within 1 s, legs return to the standing pose and hold it |
>
> Try Ctrl+C once while the robot hangs, before you rely on it. Over Wi-Fi either can fail. Someone must be able to reach the robot's power button.

## 5.3 Launch and stand up

```bash
ros2 launch go1_bringup go1_controller_manager.launch.py hardware_type:=real \
  inference_controller_config_path:=${ISAAC_ROS_WS}/policies/payload_3800/Go1Offroad-Locomotion-GO1.yaml
```

Second terminal. Wait until `ros2 control list_controllers` shows all twelve, then:

```bash
ros2 topic echo --once /joint_states             # plausible angles? move a leg by hand and repeat
ros2 topic echo --once /imu_sensor_broadcaster/imu    # tilt the robot and repeat
ros2 run go1_bringup stand up --namespace ""
```

## 5.4 Start the policy

Hand over from standing to NVIDIA's controllers. The robot keeps its pose:

```bash
ros2 control switch_controllers --deactivate stand_controller \
  --activate safety_controller inference_controller
```

Now NVIDIA's order: **first** the command, **then** the blend ratio. Third terminal, leave it running:

```bash
ros2 topic pub -r 20 /cmd_vel geometry_msgs/msg/Twist {}
```

Second terminal. Begin low while the robot hangs:

```bash
ros2 param set /safety_controller blend_ratio 0.2
ros2 param set /safety_controller blend_ratio 1.0
```

A hanging robot may step or twitch, because its feet find no ground. Violent shaking is not normal: Ctrl+C.

## 5.5 On the ground

Only when all of this worked hanging. Rope slack, but ready to catch. Same sequence: launch, `stand up`, switch, zero command,
blend ratio. The robot should stand still. Then end the zero command and steer with the keyboard:

```bash
sudo apt-get install -y ros-lyrical-teleop-twist-keyboard
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.2 -p turn:=0.3
```

Trained limits: 1.0 m/s forward and back, 0.5 m/s sideways, 1.0 rad/s turning. NVIDIA's controller does **not** cut off larger
values.

Your driver limits power with `power_protect_level` 1, the lowest of 10. If the log says `PowerProtect tripped`, raise it one
step at a time in `ros2_control.xacro`.

## 5.6 Finish

```bash
ros2 param set /safety_controller blend_ratio 0.0
ros2 control switch_controllers --deactivate inference_controller safety_controller --activate stand_controller
ros2 run go1_bringup stand down --namespace ""
```

Then Ctrl+C in the launch terminal.

---

# What NVIDIA's setup does not do

Better known now than discovered on the robot:

- **It does not stop when commands stop.** The policy goes on with the last `/cmd_vel` it received, for example when Wi-Fi drops
  while it walks. NVIDIA's controller has a setting against this, used in one of its example configurations but missing from the
  documentation page, so I left it out. I recommend it. Under `inference_controller` in `controller_manager.yaml`:
  `topic_input_timeout_ms: 250.0`. I tested it: the legs hold their pose as soon as
  commands stop. That is fine while standing, but can make a walking robot stumble.
- **It does not notice a fall.** The safety controller checks only joint speeds. NVIDIA states that it is not a certified
  safety system.
- **`stand damp` does not stop the policy.** Your script does not know NVIDIA's controllers. Use Ctrl+C.

# Later papers, other policies

| New policy | What changes |
|---|---|
| Same robot sensors, same or different network | only the path at launch. Another rate: `decimation` |
| Another topic as input, kind in the catalog | a new group in `controller_groups.yaml` |
| Camera | NVIDIA's other runtime, [ROS2 Node LEAPP Runtime](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/concepts/ros2_nodes_runtime.html), with its own launch file |
| A kind that is not in the catalog | a [custom converter](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/add_custom_converter.html): C++ |

# If something is wrong

NVIDIA's [troubleshooting pages](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/troubleshooting/index.html) first. For the Go1:

| You see | Look at |
|---|---|
| `No LowState from 192.168.123.10` | cable, address, low-level mode on the remote |
| `UNITREE_SDK_DIR is not set` | 2.5 |
| `imu/orientation.x` not available | the rename in 2.2 |
| `Waiting for topic messages` | nothing is publishing `/cmd_vel` |
| `Safety emergency latched` | a joint moved too fast. Find out why, then stop and launch again |
| `Inference failed ... expects 'INT64'` | an old policy folder, see 3.1 |
| `Overrun detected` again and again | the timing check in Part 4 |
| blend ratio has no effect | the safety controller has latched, see above |
