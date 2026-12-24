# Run the policy on a Jetson Orin Nano, mounted on the robot

The Jetson takes over the laptop's job: driver, policy and later your navigation run on the robot. The software is the
same, built for the Jetson's ARM processor.

**First finish the [laptop guide](deploy_laptop.md) up to step 9**, on the same robot. Then only the computer is new, and
you know how the robot behaves.

> **Not tested:** the build on ARM, a real Jetson, the power bank, the robot. The same Dockerfile was tested on an x86
> PC with mock hardware.

## 1. Hardware

**Power.** The Orin Nano developer kit takes power only through its **round DC socket, 9 to 20 V**. Its USB-C port is for
data and cannot power it. Your power bank therefore needs a DC output in that range, or a USB-C "PD trigger" cable that
asks for 12 to 20 V and ends in the matching round plug. Check plug size and polarity against NVIDIA's carrier board
documentation. A 5 V USB output will not work.

Test it on the bench first: run the Jetson from the power bank for 30 minutes under load. A power bank that switches off
takes driver and policy with it.

**Mounting.** The policy was trained with a load of 0 to 4 kg whose centre is 8 to 16 cm above the middle of the trunk, up to
10 cm in front or behind it and 4 cm to the side.

- Weigh everything: power bank, Jetson, mount, cables.
- Heavy things low and in the middle. The power bank goes below, the Jetson on top.
- Fix it rigidly. A load that wobbles was never part of the training.
- Keep cables away from the legs, at every leg position. Secure the Ethernet plug: without it the robot has no control.
- Leave the robot's power button and the Jetson's fan free.

## 2. Network

```
your laptop ──Wi-Fi──► Jetson ──Ethernet──► robot's motor controller 192.168.123.10
   (SSH)                192.168.123.163
```

On the Jetson (port name from `nmcli device`):

```bash
sudo nmcli con add type ethernet ifname <port> con-name go1 \
  ipv4.method manual ipv4.addresses 192.168.123.163/24 ipv4.never-default yes
sudo nmcli con up go1
ping -c 3 192.168.123.10
```

Choose an address that no other computer in the robot uses. Known to be taken: `.10` and `.161`, and usually `.13`, `.14`,
`.15`. Disconnect the laptop's cable: **only one computer may command the motors.**

## 3. Software on the Jetson

JetPack's Ubuntu version does not matter, because ROS 2 Jazzy runs inside the container. The GPU is not used.

**Docker.** Install it and allow your user to use it: `sudo usermod -aG docker $USER`, then log in again.
If Docker does not start or cannot build, and mentions `iptables ... raw ... Table does not exist`: the Jetson's kernel
lacks a module that Docker 28 and newer expect. Either install Docker 27.5.1, or run `sudo systemctl edit docker`, add the
two lines below, and restart Docker. The second way gives up some of Docker 28's network hardening.

```ini
[Service]
Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"
```

**Project.** Push your branch from the PC, then on the Jetson:

```bash
git clone --recurse-submodules -b dev/isaac-ros-deploy <your repo's address> ~/unitree_go1_ros
cd ~/unitree_go1_ros
git lfs pull                # needs the package git-lfs
cp .env.example .env        # set ROS_DOMAIN_ID and GO1_POLICY in it
```

Take `payload_3800` here. [Choosing the policy](deploy_laptop.md#choose-the-policy) works as on the laptop. Without
internet on the Jetson's side, copy the folder with `rsync` as described there. The build still needs internet.

**Build on the Jetson.** It is the same Dockerfile. The base image, Unitree's SDK and ONNX Runtime all exist for ARM, and
the build picks the right ones by itself. Plan about 10 GB of free space:

```bash
docker compose build go1_policy
```

After a change to the code, run the build again. Only the changed parts are rebuilt. A new policy needs no build.

## 4. Check the speed, without the robot

Use the fastest power mode. List the modes with `sudo nvpmodel -p --verbose`, choose one with `sudo nvpmodel -m <number>`,
then fix the clocks. The last command is needed after every restart:

```bash
sudo jetson_clocks
```

Rehearse as in [step 2 of the laptop guide](deploy_laptop.md#2-rehearse-without-the-robot), with the profile `mock`. Let
the policy run for five minutes, stop it, and read this line in the log:

```
... policy steps, inference 0.55 ms on average, 1.11 ms at worst, 0 late
```

A step is due every 20 ms. The time runs in a thread of its own, so it does not disturb the motor loop.

| | |
|---|---|
| worst below 5 ms, `0 late` | good |
| worst above 5 ms | adds noticeable delay. Close other programs, check `nvpmodel` and `jetson_clocks` |
| `late` is not 0, or `Inference is too slow` | the network needs longer than 20 ms. Find the cause before you go on |

Repeat with your navigation software running. That is the load it will have to live with.

## 5. Operating over Wi-Fi

Work in `tmux` on the Jetson, so that a lost connection does not end your terminals. Start the driver in the background,
so that it never depends on a terminal:

```bash
ssh user@jetson.local
tmux
cd ~/unitree_go1_ros
go1() { docker exec -it go1 /entrypoint.sh "$@"; }
docker compose --profile policy up -d && docker compose --profile policy logs -f
```

**What happens when Wi-Fi drops:**

| | |
|---|---|
| Keyboard commands | stop, and the robot stands still after 0.25 s |
| Policy | **keeps running and balancing** |
| `guard` | **cannot be reached any more** |

So the stop button is not enough here. **Someone must be able to reach the robot's power button** whenever the legs are
active. A wireless stop button that works without Wi-Fi is worth having before you walk behind the robot outdoors.

Do **not** start the driver or the policy automatically at power-on. The compose file sets `restart: "no"` on purpose.

## 6. First runs

Repeat the laptop guide's steps with the Jetson and its power bank mounted. The load and the computer are new, so do not
skip ahead:

1. **Hanging, driver alone** ([step 4](deploy_laptop.md#4-driver-alone-hanging)). The sensor table can be shortened to one
   leg and the IMU. Press the stop button once.
2. **Hanging, delay** ([step 5](deploy_laptop.md#5-measure-the-delay-hanging)). Compare with the laptop's value. Stay
   below 20 ms.
3. **Hanging, policy** ([steps 6 and 7](deploy_laptop.md#6-policy-hanging-no-command)). Watch whether cables get near
   the legs.
4. **Ground, rope slack** ([step 8](deploy_laptop.md#8-on-the-ground-rope-slack)). Standing up with the load needs more
   power, so the limit may trip. Raise it one step at a time.
5. **Walk** ([step 9](deploy_laptop.md#9-walk)), starting at 0.2 m/s again. Check after each minute that nothing has come
   loose.

Normal end: `stand down`, then `docker compose --profile policy down`, then `sudo poweroff` on the Jetson, then switch off
the power bank. Cutting its power while it runs can damage its storage.

## 7. Connect navigation

Only after it walks reliably with the keyboard. The policy listens to one topic:

| | |
|---|---|
| Topic, type | `/go1/cmd_vel`, `geometry_msgs/msg/Twist` |
| Rate | 10 to 50 per second. After 0.25 s without a message the robot stands still |
| Limits | 1.0 m/s forward and back, 0.5 m/s sideways, 1.0 rad/s. Larger values are cut off |
| `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION` | the same as in `.env`, see [ros_middleware.md](ros_middleware.md) |

- It must be `Twist`, not `TwistStamped`. Nav2 has the setting `enable_stamped_cmd_vel` for this: set it to `false`.
- Only one sender at a time. Close the keyboard control when navigation runs.
- Start with low limits in the navigation software: 0.3 m/s and 0.3 rad/s.
- The robot follows commands with an error of about 0.1 m/s in simulation. Navigation must correct its position with
  its own localization. In low-level mode the driver provides **no odometry**.

## If something is wrong

First look at the [laptop guide's table](deploy_laptop.md#if-something-is-wrong). In addition:

| You see | Look at |
|---|---|
| `exec format error` | an x86 image was copied to the Jetson. Build it there |
| Docker does not start, `iptables ... raw` | step 3, Docker |
| Jetson restarts when the robot moves | power bank output, loose plug |
| `cannot load the policy` | the folder in `policies/` is incomplete, copy it again |
| `No policy '...'` | `GO1_POLICY` in `.env`. The message lists the available names |
| Worked on the laptop, shakes on the Jetson | delay (step 5 there), power mode, `jetson_clocks` |
