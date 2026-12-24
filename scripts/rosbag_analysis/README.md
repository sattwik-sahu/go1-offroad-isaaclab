# Rosbag analysis

Reads ROS 2 Jazzy recordings (MCAP) of the real Go1 and writes a PDF report. No ROS and no container needed.

## Run

```bash
cd go1_offroad
scripts/rosbag_analysis/run.sh --list             # show the recordings in logs/rosbags
scripts/rosbag_analysis/run.sh                    # analyse all
scripts/rosbag_analysis/run.sh payload            # only names containing "payload"
scripts/rosbag_analysis/run.sh 100930 '*1013*'    # several words or patterns
```

The result is in `logs/rosbag_analysis/<date_time>/report.pdf`. Other folders: `--bag-root DIR`, `--output DIR`.
`--no-pdf` stops after `report.tex`.

**Needs:** `uv` (creates `.venv` here on first use, versions in `requirements.txt`) and `latexmk` with TeX Live.
Your personal `.latexmkrc` is ignored on purpose.

**Settings:** the block at the top of `analyze_bags.py` (folders, topics, tolerances, filters, thresholds).
The values used are saved with every report in `scripts/config_used.json`.

**Check the maths:** `.venv/bin/python test_metrics.py` compares the metrics with signals whose answer is known.

## Result folder

| Path | Content |
|---|---|
| `report.pdf`, `report.tex` | the report |
| `figures/per_bag/`, `figures/aggregate/` | all plots as vector PDF |
| `tables/` | `dataset_quality.csv`, `per_bag_metrics.csv`, `aggregate_metrics.csv` |
| `processed/per_bag/<name>/` | signals (`signals.npz`), every transition, every steady segment, joints |
| `logs/analysis.log` | warnings, failed recordings |
| `scripts/` | copy of the scripts and settings. To run the copy, pass `--bag-root` and `--output` |

## How the metrics are calculated

The report has all equations. In short:

| Metric | Method |
|---|---|
| Reference | last `/go1/cmd_vel`; zero as soon as `cmd_vel_guard` commands zero after 0.5 s of silence |
| Turn rate | **measured**, IMU gyroscope |
| Linear velocity | a recorded `nav_msgs/Odometry` topic if there is one. Otherwise an **estimate**: loaded feet do not slip, the accelerometer fills in changes faster than 0.2 s |
| MAE, RMSE, bias, 95 %, IAE, NMAE | while the component is commanded, transients included; also for the whole recording |
| Steady state | every constant command without its first 0.8 s, settled or not |
| Delay, t50, rise | 10 %, 50 % and 10 to 90 % of the step, 20 Hz filter |
| Settling | 0.3 s within ±0.1 m/s or ±0.2 rad/s. Success rate only from commands of at least 1 s |
| Roll, pitch | IMU orientation: mean = inclination, standard deviation = oscillation |
| Acceleration, jerk | gravity removed with the IMU orientation, 20 Hz filter |
| Joints | RMS while walking, peaks over the recording, share of the URDF limits |
| Across recordings | one value per recording. Confidence intervals from 5 recordings on |

## Limits

- The linear velocity estimate is **not ground truth**. It cannot notice slipping feet. The report shows how much it changes
  with its settings; smaller differences mean nothing.
- Joint effort is the motor's own torque estimate.
- Ground, payload and policy are not in the recordings. Only the folder name hints at them.
- Discussion and conclusion are generated from the numbers by fixed rules. Read them critically.

## Record better bags

- Add `/go1/applied_joint_commands` (the policy's joint targets).
- Hold each command for 3 s or longer. Most commands so far are too short for steady-state values.
- Repeat the same course several times per policy, and note ground and payload.
- Record an independent velocity: motion capture, or visual or lidar odometry as `nav_msgs/Odometry`.
