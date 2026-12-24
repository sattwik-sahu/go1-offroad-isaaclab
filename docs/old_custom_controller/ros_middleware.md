# Switch to Cyclone DDS or Zenoh

ROS 2 sends topics through a replaceable "middleware". Fast DDS is the default. Cyclone DDS and Zenoh are already in the
image, so switching is **a setting, not a rebuild**.

**What it affects:** `/go1/cmd_vel`, `/go1/joint_states`, `ros2 control`, `stand`, `policy`. **What it does not affect:**
the motor commands. They go from the driver to the robot over Unitree's own protocol, so the policy walks the same.

**When to switch:** start with Fast DDS. Change when your navigation stack uses another one, or when topics are
unreliable over Wi-Fi. Zenoh suits Wi-Fi well, because it uses plain TCP connections instead of multicast.

**The rule:** every program that talks to the robot needs the same `RMW_IMPLEMENTATION` and `ROS_DOMAIN_ID`. Programs
with different middlewares do not see each other, usually without any error message.

## Cyclone DDS

In `.env`:

```bash
RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

Restart. Cyclone uses **one** network interface. On a computer with Wi-Fi and the robot's cable, it may pick the cable, and
your other computer then sees nothing. In that case copy `deploy/rmw/cyclonedds.xml` from `go1_offroad` to
`config/cyclonedds.xml`, enter the interface's name as its comment describes, and add to `x-go1-control` in
`compose.yaml`:

```yaml
    CYCLONEDDS_URI: "${CYCLONEDDS_URI:-}"                           # under environment
```

For the service `go1_policy`, add the same line under its own `environment` and this one under `volumes`:

```yaml
      - ./config/cyclonedds.xml:/ros2_ws/config/cyclonedds.xml:ro
```

Then set `CYCLONEDDS_URI=file:///ros2_ws/config/cyclonedds.xml` in `.env`.

## Zenoh

In `.env`:

```bash
RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

Zenoh needs one router per computer, through which the programs find each other:

```bash
docker compose --profile zenoh --profile policy up
```

- **Router already running?** They all use port 7447, so start only one and leave out `--profile zenoh`.
- **Mock:** starts its own router inside the container. Use only `--profile mock`.
- **Two computers,** for example the Jetson and a laptop: each runs a router, and one is told the other's address. Add
  this to the service `zenoh_router` in `compose.yaml`, under `environment` together with the three lines from
  `x-go1-control`, because a service's own block replaces the shared one:

  ```yaml
      ZENOH_CONFIG_OVERRIDE: "connect/endpoints=${ZENOH_ROUTER_PEERS:-[]}"
  ```

  On the laptop, set `ZENOH_ROUTER_PEERS=["tcp/<jetson address>:7447"]` in `.env` and run
  `docker compose --profile zenoh up`.

## Check after switching

1. Mock hardware: `stand up`, `policy start`, keyboard, stop button in `guard`.
2. From every computer that should take part: `ros2 topic hz /go1/joint_states`.
3. Robot hanging: stop button, then close the keyboard program while the robot is commanded to move. It must go back to
   standing after 0.25 s.

Always repeat step 3. The stop button travels over the middleware too.
