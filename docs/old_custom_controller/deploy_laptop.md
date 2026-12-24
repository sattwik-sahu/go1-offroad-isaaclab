# Test the policy from a laptop, over Ethernet

The laptop runs your driver and the policy. The robot only receives motor commands through the cable. Do this before the
[Jetson](deploy_jetson.md): you can see everything, and nothing is mounted on the robot yet.

> **Not tried on a real robot so far**, neither the driver nor the policy. Every step below can go wrong.
> - **Two people.** One at the computer, one at the robot who can reach its power button at any time.
> - **Robot hanging** from a stand, feet clear of the floor, until step 8. Keep hands away from the legs: they pinch.
> - **Go on only if the step worked.** The steps are ordered so that each new risk comes alone.

## How it works

```
keyboard ──/go1/cmd_vel──► policy_controller ──► your driver ══Ethernet══► robot's motor controller
                                 ▲  (50 Hz)           (500 Hz)                   │
                                 └──────── joint angles, speeds, IMU ◄───────────┘
```

Driver and policy run in one program inside one container, called `go1`. ROS topics carry only your velocity commands.

## 1. Set up once

**The laptop needs no GPU.** The policy is a small network that runs on one CPU core. You need Linux, a recent Docker
with the Compose plugin (tested with Compose 5.8.1), an Ethernet port, and about 10 GB of free disk space. Isaac
Lab, PyTorch and CUDA are not installed.

1. **Prepare `unitree_go1_ros`.** Make the changes in [ros_repo_changes.md](ros_repo_changes.md) on the branch
   `dev/isaac-ros-deploy`. **Do not skip step 5 there:** without it, `stand damp` does not stop the policy.
2. **Get it onto the laptop.** Push the branch and clone it there, or copy the folder directly:

   ```bash
   rsync -a --exclude build --exclude install --exclude log /path/to/unitree_go1_ros/ user@laptop:unitree_go1_ros/
   ```

   A clone also needs `git submodule update --init && git lfs pull` (Unitree's SDK and the robot's meshes).
   `go1_offroad` is not needed on the laptop.
3. **Settings and build**, on the laptop. Every later command runs in this folder:

   ```bash
   cd ~/unitree_go1_ros
   cp .env.example .env        # set ROS_DOMAIN_ID and GO1_POLICY in it
   docker compose build go1_policy
   ```

   The first build downloads ROS packages and can take long on a slow connection.
4. In every terminal, define this shortcut. It runs a command inside the container:

   ```bash
   go1() { docker exec -it go1 /entrypoint.sh "$@"; }
   ```

### Choose the policy

Each folder in `policies/` is one policy. `GO1_POLICY` in `.env` names the one to use:

| Folder | Checkpoint | For |
|---|---|---|
| `payload_3800` | iteration 3800 | robot with power bank and Jetson. Trained with loads and delays. **Use this if unsure** |
| `bare_2950` | iteration 2950 | comparison. Never trained with loads or delays |

For a single start, without editing the file:

```bash
GO1_POLICY=bare_2950 docker compose --profile mock up
```

The log confirms the choice: `POLICY: bare_2950 (model_2950.pt)`. A wrong name stops the start and lists the available
policies. The policy cannot be changed while the robot runs: stop, then start again.

**Add another checkpoint.** A `.pt` file must be converted first, and **only that needs the GPU**, so do it on the
training PC, in `go1_offroad`, and copy the result:

```bash
deploy/add_policy.sh logs/rsl_rl/go1_offroad/<run>/model_3400.pt my_policy
rsync -a deploy/policies/my_policy user@laptop:unitree_go1_ros/policies/
```

No image needs to be rebuilt. Rehearse every new policy on mock hardware, then with the robot hanging.

## 2. Rehearse without the robot

Practise the whole procedure on simulated hardware, until starting and stopping is a habit.

```bash
docker compose --profile mock up                        # terminal 1: driver and policy, keep it visible
go1 ros2 run go1_policy_controller policy guard         # terminal 2: THE STOP BUTTON, press any key
go1 ros2 run go1_bringup stand up                       # terminal 3: operate
go1 ros2 run go1_policy_controller policy start
go1 keyboard_teleop --ros-args -p speed:=0.2 -p turn:=0.3     # hold a key to move, Ctrl-C to leave
```

Now press a key in terminal 2. It must say `Stopped: all joints in damping.` If the policy
ever stops itself, this terminal shows the reason. The mock has no physics, so odd joint angles
are normal. Terminal 1 reports the computing time at each stop, for example `inference 0.55 ms on average, 1.11 ms at worst, 0 late`.
A step is due every 20 ms, so there is plenty of room. `late` must be 0. After five late steps in a row the policy stops
itself. End with Ctrl-C in terminal 1.

## Ways to stop

| | How | What happens |
|---|---|---|
| 1 | any key in the `guard` terminal | legs go soft at once, the robot sinks down |
| 2 | `go1 ros2 run go1_bringup stand down` | lies down in a controlled way, then soft. The normal way to finish |
| 3 | Ctrl-C in terminal 1 | the driver sends damping, then ends |
| 4 | robot's power button | the only one that works if the computer or cable fails |

**The Unitree remote:** do not count on it in low-level mode. Find out in step 4 what it still does.

## 3. Connect

**Network.** Plug the cable into the robot's Ethernet port and give the laptop a fixed address. Find the port's name
with `nmcli device`:

```bash
sudo nmcli con add type ethernet ifname <port> con-name go1 \
  ipv4.method manual ipv4.addresses 192.168.123.162/24 ipv4.never-default yes
sudo nmcli con up go1
ping -c 3 192.168.123.10        # motor controller
```

`never-default` keeps your internet on Wi-Fi.

**Low-level mode.** Robot lying or hanging with legs free, then on the remote: `L2+A`, `L2+B`, `L1+L2+START`. This is the
sequence from your own docs. Compare it with the manual for your firmware.

**Laptop.** Plug in the charger and switch off sleep. Check that the power limit is 1.

## 4. Driver alone, hanging

```bash
docker compose --profile policy up
```

Expect `Connected to the Go1. Joints are in damping until a controller claims them.` Start `guard` in terminal 2 as
rehearsed. Nothing moves yet, so move the robot by hand and read the sensors:

```bash
go1 ros2 topic echo --once /go1/joint_states
go1 ros2 topic echo /go1/imu_sensor_broadcaster/imu --field angular_velocity
go1 ros2 topic echo /go1/imu_sensor_broadcaster/imu --field orientation
```

| Move by hand | Must change |
|---|---|
| any leg to its left (robot's view) | that leg's `hip` goes **up** |
| upper leg so that the foot goes backwards | that leg's `thigh` goes **up** |
| stretch a knee | that leg's `calf` goes **up**, from about −2.7 towards −0.9 |
| tip the nose down | angular velocity `y` is **positive** while moving |
| roll onto its right side | angular velocity `x` is **positive** while moving |
| turn left | angular velocity `z` is **positive** while moving |
| hold it level | orientation `x` and `y` near 0 |
| hold the nose down, heading unchanged since power-on | orientation `y` **positive** |

Do this for **all four legs**, and check that the right leg's name changes. **Stop here if anything differs.** A wrong
sign makes the policy push the wrong way.

Then move the legs with the driver:

```bash
go1 ros2 run go1_bringup stand up
go1 ros2 run go1_bringup stand down
```

**Try out failures now, while it hangs.** Stand up again, then:

1. Press the stop button in `guard`. The legs must go soft.
2. Stand up, then pull the Ethernet cable. Terminal 1 reports `No LowState`. Note what the **robot** does: I could not
   find out whether its motors go soft by themselves or keep the last command. If they stay stiff, only the power button
   helps when a cable breaks.
3. Press buttons on the remote and note whether any of them stops the motors.

## If the driver has switched to damping

After `No LowState` or `PowerProtect tripped` the driver stays in damping, although controllers may still be listed as
active. Restart everything: Ctrl-C in terminal 1, then `up` again.

If `PowerProtect` trips, raise `power_protect_level` by one and repeat the step. Where it is set:
[power limit](ros_repo_changes.md#later-recommended-power-limit-as-a-setting). For comparison, the published
[walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) project ran its Go1 at level 9. Do not jump there:
the limit is what protects you from a policy that thrashes.

## 5. Measure the delay, hanging

The policy was trained for 0 to 20 ms between sensor and motor.

```bash
go1 ros2 run go1_bringup stand up
go1 ros2 run go1_policy_controller measure_delay
```

One knee twitches 40 times by 0.1 rad, then all legs go soft. It prints the time until the torque reacts. The ROS
topics in between add a little, about 3 ms here on mock hardware.

- **Below 20 ms:** go on.
- **Above:** do not walk. Train with a larger delay first: `delay` in `conf/randomization/default.yaml`.
- **Repeat after a few minutes.** If the value has grown, old sensor packets are piling up in the driver.

## 6. Policy, hanging, no command

```bash
go1 ros2 run go1_bringup stand up
go1 ros2 run go1_policy_controller policy start
```

The change from standing to policy takes 1 s. The legs may step or swing, because the feet find no ground and the policy
never trained in the air. That is fine for a few seconds. **Stop at once** if legs shake fast, buzz, or hit their end
stops.

Stop it three times with each method, then feel the motors. They should be warm at most.

## 7. Commands, hanging

Start the policy again and run `keyboard_teleop` as in step 2. `i` forward, `,` backward, `j`/`l` turn, `Shift+J`/`L`
sideways. Check that the legs react and calm down when you release the key. If the laptop stops sending, the policy
returns to standing after 0.25 s.

## 8. On the ground, rope slack

Flat, soft, non-slippery floor, 2 m free all around. The rope catches the robot but does not carry it.

1. `stand up` from lying. Adjust the power limit here if needed.
2. `policy start`, **no command**, for 10 s. It must stand quietly.
3. Push the trunk gently. It should take a step and stand again.
4. `stand down`.

## 9. Walk

One change at a time, one minute each, rope still on:

1. forward 0.2 m/s, then backward
2. turning 0.3 rad/s, then sideways 0.2 m/s
3. 0.4 m/s, then 0.6 m/s
4. without the rope
5. grass, then a gentle slope, then uneven ground

The policy limits commands to 1.0 m/s forward, 0.5 m/s sideways and 1.0 rad/s. **Never** stairs, kerbs, holes or deep mud:
it has no camera and was not trained for them.

## Record every run

In another terminal, before `policy start`. The file lands in the container, so copy it out before you stop it:

```bash
go1 ros2 bag record -o /tmp/run1 /go1/joint_states /go1/imu_sensor_broadcaster/imu /go1/cmd_vel
docker cp go1:/tmp/run1 .
```

With such a recording we can compare the real robot with the simulation, and retrain if they differ.

## If something is wrong

| You see | Look at |
|---|---|
| `No LowState from 192.168.123.10` at the start | low-level mode, cable, laptop address, `ping`, a second driver running |
| `Not starting: ... Stand up first` | `stand up` did not finish, or the robot hangs so low that legs are pushed |
| Legs move wildly at once | stop. Repeat the table in step 4 |
| Shaking or buzzing | delay (step 5) |
| Soft legs for no visible reason | the reason is in terminal 1: tilt, power limit, lost connection, slow computer |
| `Inference is too slow` | charger, power-saving mode, other programs |
| `Failed to activate stand_controller` right after the start | controllers are still loading: wait five seconds, try again |
| `No controller manager found` | container not running, or another `ROS_DOMAIN_ID` |
| Walks, but drifts | payload off-centre |

Next: [the same on the Jetson](deploy_jetson.md).
