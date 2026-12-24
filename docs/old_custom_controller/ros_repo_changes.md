# Put the policy controller into `unitree_go1_ros`

**Goal:** everything that runs on the robot lives in `unitree_go1_ros`. This project only trains and exports policies.
A policy is then a folder that is mounted. Any policy of the lab runs
this way, without changing or rebuilding the ROS repo.

```
go1_offroad                                unitree_go1_ros
train → export → deploy/policies/<name> ──copy──► policies/<name> ──mounted──► container `go1`: driver + controller
```

**You make the changes.** There are seven steps. They were rehearsed on a copy of your branch `dev/low-level`
(commit `8c93b62`), including the image build and runs on mock hardware.

## 1. New branch

```bash
cd /path/to/unitree_go1_ros
git switch dev/low-level
git switch -c dev/isaac-ros-deploy
```

It starts from `dev/low-level`, because the policy needs the low-level driver.

## 2. Copy the controller and the policies

```bash
SRC=/path/to/go1_offroad
cp -r $SRC/deploy/go1_policy_controller src/
mkdir policies
cp -r $SRC/deploy/policies/payload_3800 $SRC/deploy/policies/bare_2950 policies/
```

`src/go1_policy_controller` is an ordinary ROS 2 package: your Dockerfile finds and builds it without being told. It
contains the C++ controller for any LEAPP policy, launch files, and the commands `policy start | stop | guard` and `measure_delay`.

## 3. ONNX Runtime in `docker/Dockerfile`

The library that computes the policy. It is not available as a ROS package. Put this in the stage `base`, just before
`# Set workspace dir`, so that the image and your devcontainer both get it:

```dockerfile
# ONNX Runtime runs the walking policies on the CPU. Official release for x86 and ARM (Jetson)
ARG ONNXRUNTIME_VERSION=1.32.0
RUN case "$(uname -m)" in x86_64) A=x64 ;; aarch64) A=aarch64 ;; *) echo "unsupported CPU"; exit 1 ;; esac \
    && apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/onnxruntime \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-${A}-${ONNXRUNTIME_VERSION}.tgz" \
       | tar -xz --strip-components=1 -C /opt/onnxruntime
```

`uname -m` chooses the x86 or the ARM version, so the same Dockerfile works on the laptop and on the Jetson.

## 4. Two services in `compose.yaml`

Insert them before `# rmw_zenoh needs one router per machine`:

```yaml
  # Low level plus a walking policy from policies/, loaded INACTIVE. Choose it with GO1_POLICY.
  go1_policy: &go1-policy
    <<: *go1-control
    container_name: go1
    pull_policy: never      # `up` only starts what was built
    restart: "no"           # never let the robot start by itself
    profiles:
      - policy
    environment:
      ROS_DOMAIN_ID: "${ROS_DOMAIN_ID:-0}"
      RMW_IMPLEMENTATION: "${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
      FASTDDS_BUILTIN_TRANSPORTS: "${FASTDDS_BUILTIN_TRANSPORTS:-UDPv4}"
      GO1_POLICY: "${GO1_POLICY:-}"
    volumes:
      - ${GO1_POLICIES_DIR:-./policies}:/policies:ro
      - ${GO1_LOW_PARAMS:-./config/params.low.yaml}:/ros2_ws/config/params.yaml:ro
      - ${GO1_POLICY_PARAMS:-./src/go1_policy_controller/config/policy_controller.yaml}:/ros2_ws/config/policy.yaml:ro
      - ./src/go1_tools/scripts/keyboard_teleop:/usr/local/bin/keyboard_teleop:ro
    cap_add:
      - SYS_NICE
    ulimits:
      rtprio: 99
      memlock: -1
    command: >
      ros2 launch go1_policy_controller robot.launch.py
      params_file:=/ros2_ws/config/params.yaml
      policy_params:=/ros2_ws/config/policy.yaml
      namespace:=${GO1_NAMESPACE:-go1}

  # The same on simulated hardware. No network, so it can never reach a robot.
  go1_policy_mock:
    <<: *go1-policy
    profiles:
      - mock
    network_mode: none
    ipc: private
    command: >
      bash -c '[ "$$RMW_IMPLEMENTATION" != rmw_zenoh_cpp ] || ros2 run rmw_zenoh_cpp rmw_zenohd &
      exec ros2 launch go1_policy_controller robot.launch.py use_mock_hardware:=true
      params_file:=/ros2_ws/config/params.yaml policy_params:=/ros2_ws/config/policy.yaml'
```

Why some lines are there:

- `pull_policy: never`: `up` starts the robot software or fails at once. It never begins a long build in the field.
- `container_name: go1`: gives every command a fixed target.
- `keyboard_teleop`: your image leaves out `go1_tools`, so the script is mounted.
- `network_mode: none` for the mock: it cannot reach a real robot by mistake.

## 5. `stand` must also stop the policy

**This one matters for safety.** `stand damp` switches off only the controllers in its list. Today it would print
"Released to damping" while the policy keeps moving the legs. In `src/go1_bringup/scripts/stand`:

```diff
@@ -24,3 +24,3 @@ CONTROLLER = 'stand_controller'
 OTHERS = ['position_controller', 'velocity_controller', 'effort_controller',
-          'kp_controller', 'kd_controller']
+          'kp_controller', 'kd_controller', 'policy_controller']
 JOINTS = [f'{leg}_{part}_joint'
```

Controllers that are not loaded are skipped, so `stand` still works without a policy.

## 6. Small files

`.dockerignore`, add at the end of the docs block:

```
# Policies are mounted, not built in: adding one needs no rebuild
policies/
```

`.env.example`, and the same in your own `.env`:

```bash
# Walking policy: a folder name in policies/
GO1_POLICY=payload_3800
# Policies of another project, kept outside this repo
# GO1_POLICIES_DIR=/path/to/my_paper/policies
```

## 7. Build and check

```bash
git diff                                   # compare with this page
BUILDX_BUILDER=default docker compose build go1_policy     # "default" reuses what is already downloaded on this PC
docker compose --profile mock up -d && docker compose --profile mock logs -f
```

Wait for `POLICY: payload_3800 (model_3800.pt)` and `Loaded policy_controller`, then leave the log with Ctrl-C. The
container keeps running.

If `stand up` says "Failed to activate stand_controller", the controllers are still loading: wait five seconds, try again.

```bash
go1() { docker exec -it go1 /entrypoint.sh "$@"; }
go1 ros2 run go1_bringup stand up
go1 ros2 run go1_policy_controller policy start      # Policy running.
go1 ros2 run go1_bringup stand damp
go1 ros2 control list_controllers -c /go1/controller_manager    # policy_controller: inactive = step 5 works
docker compose --profile mock down
```

Then commit. The two policies are 1.9 MB each, small enough for Git, and the Jetson gets them with `git pull`:

```bash
git add src/go1_policy_controller policies docker compose.yaml .dockerignore .env.example src/go1_bringup
git commit -m "feat: run exported walking policies with ros2_control"
```

Continue with the [laptop guide](deploy_laptop.md).

## Later, recommended: power limit as a setting

Unitree's SDK watches the motors' power, and the driver goes to damping above a limit: 1 means 10 %, 10 means 100 %.
Your URDF fixes it at 1. That is right for the first tests, but standing up with a payload may exceed it. Until you make
this change, you raise it in `src/go1_description/xacro/ros2_control.xacro` and rebuild.

The value travels like `robot_ip`: params file → launch file → URDF → driver.

**1.** `config/params.low.yaml`, in the block `go1_hardware`:

```diff
     local_port: 8090
+    power_protect_level: 1      # 1..10 = 10%..100% power limit. Start at 1
```

**2.** `src/go1_bringup/launch/go1_low.launch.py`, the list of values copied from that block:

```diff
-UDP_KEYS = ("robot_ip", "robot_port", "local_port")
+UDP_KEYS = ("robot_ip", "robot_port", "local_port", "power_protect_level")
```

**3.** `src/go1_description/launch/description.launch.py`, in `XACRO_ARGS`:

```diff
     "local_port": ("8090", "Low-level only: local UDP port"),
+    "power_protect_level": ("1", "Low-level only: power limit, 1..10 = 10%..100%"),
 }
```

**4.** `src/go1_description/xacro/robot.xacro`, in two places:

```diff
     <xacro:arg name="local_port" default="8090"/>
+    <xacro:arg name="power_protect_level" default="1"/>
```
```diff
-    <xacro:go1_ros2_control use_mock_hardware="$(arg use_mock_hardware)" robot_ip="$(arg robot_ip)"
+    <xacro:go1_ros2_control power_protect_level="$(arg power_protect_level)"
+                            use_mock_hardware="$(arg use_mock_hardware)" robot_ip="$(arg robot_ip)"
```

**5.** `src/go1_description/xacro/ros2_control.xacro`, in two places:

```diff
-    <xacro:macro name="go1_ros2_control" params="use_mock_hardware robot_ip robot_port local_port">
+    <xacro:macro name="go1_ros2_control" params="use_mock_hardware robot_ip robot_port local_port power_protect_level">
```
```diff
-                    <param name="power_protect_level">1</param>
+                    <param name="power_protect_level">${power_protect_level}</param>
```

Rebuild once. Afterwards the limit is one number in `config/params.low.yaml`.

## How a new paper uses this repo

After the seven steps, **nobody edits this repo for a new policy.** A paper needs only a folder of its own:

```
my_paper/policies/walk_v1/
├── <name>.yaml, .onnx, .safetensors     exported with LEAPP
└── deploy.yaml                          only if the policy has unusual inputs or outputs
```

```bash
# in the .env of unitree_go1_ros, or in front of the command
GO1_POLICIES_DIR=/path/to/my_paper/policies
GO1_POLICY=walk_v1
```

1. **Export** with LEAPP.
2. **Start on mock hardware.** If something is not connected, the log lists every open input and output, with an example
   to copy into `deploy.yaml`.
3. **Read the connections** in the log. Are units, order and axes the same as in training?
4. **Hang the robot**, and follow the [laptop guide](deploy_laptop.md) from step 4.

Cameras, foot force, other commands, torque output and several networks are covered by `deploy.yaml`. What needs real
computation, such as a height map or a large vision network on the GPU, runs as a separate ROS node in the paper's repo.
All settings and the limits: **[deploy_yaml.md](deploy_yaml.md)**.

From `go1_offroad`, export and add a checkpoint with `deploy/add_policy.sh <checkpoint.pt> <name>`, then copy
`deploy/policies/<name>`.
