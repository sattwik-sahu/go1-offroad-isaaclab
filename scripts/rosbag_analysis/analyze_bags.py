"""Evaluate real-robot rosbags of the Go1 policy and write a PDF report.

    .venv/bin/python analyze_bags.py --list                 # show the recordings
    .venv/bin/python analyze_bags.py                        # analyse all of them
    .venv/bin/python analyze_bags.py payload 100930         # only those whose name contains one of these words

Bags are opened read-only. See README.md for the method.
"""

import argparse
import fnmatch
import json
import logging
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

import metrics as M

# =============================================================== CONFIGURATION
PROJECT = Path(__file__).resolve().parents[2]

BAG_ROOT = PROJECT / "logs/rosbags"                # searched recursively
OUTPUT_DIR = PROJECT / "logs/rosbag_analysis"      # a folder named after date and time is created inside

VELOCITY_TOPIC = "/go1/cmd_vel"                    # velocity requested from outside
POLICY_COMMAND_TOPIC = "/go1/policy/cmd_vel"       # velocity request handed to the policy (NOT robot motion)
IMU_TOPIC = "/go1/imu_sensor_broadcaster/imu"
JOINT_STATE_TOPIC = "/go1/joint_states"
TF_TOPIC = "/tf"
TF_STATIC_TOPIC = "/tf_static"
ACTIVE_TOPIC = "/go1/inference_controller/is_active"
DESCRIPTION_TOPIC = "/go1/robot_description"

# The component keys are vx, vy [m/s] and wz [rad/s]
SETTLING_TOLERANCE = {"vx": 0.10, "vy": 0.10, "wz": 0.20}   # 20 % of the usual 0.5 m/s and 1.0 rad/s commands
SETTLING_DWELL = 0.3                               # s inside the tolerance that count as settled
SETTLING_MIN_WINDOW = 1.0                          # s a command must last before "not settled" is a failure
TRANSITION_WINDOW = 3.0                            # s after a change that belong to the transition, at most
TRANSITION_MIN_WINDOW = 0.3                        # s; shorter commands are counted but not evaluated
COMMAND_THRESHOLD = 0.05                           # m/s or rad/s; smaller commands count as zero
COMMAND_TIMEOUT = 0.5                              # s of silence after which the guard node commands zero
STEADY_STATE_EXCLUDE = 0.8                         # s after every command change that never count as steady
STEADY_STATE_MIN = 0.3                             # s a segment must have left after that

FILTER_CUTOFF = 20.0                               # Hz, IMU acceleration, angular velocity and jerk
VELOCITY_FILTER_CUTOFF = 5.0                       # Hz, base velocity and turn rate for tracking errors and settling
TRANSIENT_FILTER_CUTOFF = 20.0                     # Hz, the same signals for delay and rise time
FILTER_ORDER = 2                                   # per pass; the filter runs forwards and backwards

MAX_GAP = 0.02                                     # s; nothing is interpolated across longer sensor gaps
MAX_CLOCK_OFFSET = 0.05                            # s between header and bag time before bag time is used instead
FOOT_FORCE_THRESHOLD = 20.0                        # N, a foot above this carries weight
FUSION_TIME = 0.2                                  # s, slower changes come from the feet, faster ones from the accelerometer
FOOT_OUTLIER_SPEED = 0.3                           # m/s, a foot that disagrees more than this loses influence
WALK_MARGIN = 0.5                                  # s after a command that still count as walking
TRAINED_RANGE = {"vx": 1.0, "vy": 0.5, "wz": 1.0}    # largest commands seen in training (conf/commands)
FALL_ANGLE = 45.0                                  # deg of roll or pitch
# ============================================================================

CONFIG = {k: v for k, v in list(globals().items()) if k.isupper() and k not in ("M", "PROJECT", "CONFIG")}
CFG = SimpleNamespace(**CONFIG)
HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("analysis")
KEY_TOPICS = [VELOCITY_TOPIC, POLICY_COMMAND_TOPIC, IMU_TOPIC, JOINT_STATE_TOPIC, TF_TOPIC, TF_STATIC_TOPIC, ACTIVE_TOPIC]


# ------------------------------------------------------------------ reading
def find_bags(root):
    """Every folder below ``root`` with a metadata.yaml."""
    return sorted(p.parent for p in Path(root).rglob("metadata.yaml"))


def select(bags, words):
    """Keep bags whose name equals, contains or matches (``*``) one of the words. A word without a match is an error."""
    if not words:
        return bags
    chosen = []
    for w in words:
        w = Path(w).name
        hit = [b for b in bags if w in b.name or fnmatch.fnmatch(b.name, w)]
        if not hit:
            sys.exit(f"No recording matches '{w}'. Available:\n  " + "\n  ".join(b.name for b in bags))
        chosen += [b for b in hit if b not in chosen]
    return sorted(chosen)


def read_bag(path):
    """Read one bag into plain arrays. Bag times are int64 nanoseconds."""
    store = get_typestore(Stores.ROS2_JAZZY)
    raw = defaultdict(list)
    times = defaultdict(list)
    errors, tf_pairs, odom = Counter(), Counter(), {}
    out = dict(names=None, imu_frame=None, urdf=None, active=[], log=[], diag=None)
    with Reader(path) as reader:
        types = {c.topic: c.msgtype for c in reader.connections}
        for con, stamp, data in reader.messages():
            topic = con.topic
            times[topic].append(stamp)
            wanted = topic in KEY_TOPICS + [DESCRIPTION_TOPIC, "/rosout", "/diagnostics"] or con.msgtype == "nav_msgs/msg/Odometry"
            if not wanted:
                continue
            try:
                m = store.deserialize_cdr(data, con.msgtype)
            except Exception as e:  # a damaged message must not end the analysis
                errors[f"{topic}: {type(e).__name__}"] += 1
                continue
            if hasattr(m, "header"):
                head = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            if topic in (VELOCITY_TOPIC, POLICY_COMMAND_TOPIC):
                raw[topic].append((stamp, [m.linear.x, m.linear.y, m.angular.z]))
            elif topic == IMU_TOPIC:
                o, w, a = m.orientation, m.angular_velocity, m.linear_acceleration
                raw[topic].append((stamp, head, [o.x, o.y, o.z, o.w, w.x, w.y, w.z, a.x, a.y, a.z]))
                out["imu_frame"] = m.header.frame_id
            elif topic == JOINT_STATE_TOPIC:
                if out["names"] is None:
                    out["names"] = list(m.name)
                n = len(out["names"])
                if list(m.name) != out["names"]:
                    errors["joint order changed"] += 1
                    continue
                full = lambda v: list(v) if len(v) == n else [np.nan] * n
                raw[topic].append((stamp, head, full(m.position) + full(m.velocity) + full(m.effort)))
            elif topic in (TF_TOPIC, TF_STATIC_TOPIC):
                for t in m.transforms:
                    tf_pairs[(topic, t.header.frame_id, t.child_frame_id)] += 1
            elif topic == ACTIVE_TOPIC:
                out["active"].append((stamp, bool(m.data)))
            elif topic == DESCRIPTION_TOPIC:
                out["urdf"] = m.data
            elif topic == "/rosout":
                out["log"].append((stamp, m.level, m.name, m.msg))
            elif topic == "/diagnostics":
                out["diag"] = {s.name: (s.message, {v.key: v.value for v in s.values}) for s in m.status}
                for s in m.status:
                    for v in s.values:
                        if v.key == "freeze_controller.state" and v.value == "active":
                            out["froze"] = True
            else:
                v = m.twist.twist
                odom.setdefault(topic, []).append((head, [v.linear.x, v.linear.y, v.angular.z]))
        out |= dict(start=reader.start_time, duration=reader.duration * 1e-9, count=reader.message_count, types=types)
    col = lambda t, k: np.array([r[k] for r in raw[t]], dtype=np.int64 if k < 2 else float)
    for key, topic in (("ext", VELOCITY_TOPIC), ("pol", POLICY_COMMAND_TOPIC)):
        t = np.array([r[0] for r in raw[topic]], np.int64)
        out[key] = np.c_[(t - out["start"]) * 1e-9, np.array([r[1] for r in raw[topic]], float)] if len(t) else np.empty((0, 4))
    for key, topic in (("imu", IMU_TOPIC), ("joint", JOINT_STATE_TOPIC)):
        out[key] = dict(bag=col(topic, 0), head=col(topic, 1), x=col(topic, 2)) if raw[topic] else None
    out["times"] = {k: np.array(v, np.int64) for k, v in times.items()}
    out["odom"] = {k: (np.array([a for a, _ in v], np.int64), np.array([b for _, b in v])) for k, v in odom.items()}
    return out | dict(errors=dict(errors), tf_pairs=tf_pairs)


# ------------------------------------------------------------------ inspection
def stream_quality(bag, head, x):
    """Timing of one sensor stream, with nanosecond integers as input."""
    dt = np.diff(head) * 1e-9
    off = (bag - head) * 1e-9
    med = float(np.median(dt))
    return dict(n=len(head), rate_hz=1 / med, dt_max_ms=float(dt.max() * 1e3), n_late=int(np.sum(dt > 1.5 * med)),
                n_gaps=int(np.sum(dt > MAX_GAP)), n_duplicate=int(np.sum(dt == 0)), n_backwards=int(np.sum(dt < 0)),
                n_nonfinite=int(np.sum(~np.isfinite(x).all(1))), offset_median_ms=float(np.median(off) * 1e3),
                offset_p99_ms=float(np.percentile(off, 99) * 1e3), offset_max_ms=float(off.max() * 1e3),
                offset_drift_ms=float((np.median(off[-500:]) - np.median(off[:500])) * 1e3),
                missing_pct=float(100 * max(0.0, 1 - (len(head) - 1) * med / ((head[-1] - head[0]) * 1e-9))))


def inspect(d, path):
    """Dataset-quality summary of one bag, plus a list of issues in plain words."""
    q = dict(recording=path.name, start=str(pd.Timestamp(d["start"], unit="ns", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")),
             duration_s=d["duration"], messages=d["count"], topics={}, issues=[], streams={})
    for topic, typ in sorted(d["types"].items()):
        t = d["times"].get(topic, np.array([], np.int64))
        dt = np.diff(t) * 1e-9
        q["topics"][topic] = dict(type=typ, count=len(t), rate_hz=float(len(dt) / dt.sum()) if len(dt) and dt.sum() > 0 else np.nan,
                                  median_dt_s=float(np.median(dt)) if len(dt) else np.nan, max_dt_s=float(dt.max()) if len(dt) else np.nan)
    for topic in KEY_TOPICS:
        if not q["topics"].get(topic, {}).get("count"):
            q["issues"].append(f"{topic} is missing or empty")
    for key, name in (("imu", "IMU"), ("joint", "joint states")):
        if d[key] is None:
            continue
        s = q["streams"][key] = stream_quality(d[key]["bag"], d[key]["head"], d[key]["x"])
        if s["n_gaps"]:
            q["issues"].append(f"{name}: {s['n_gaps']} gaps longer than {MAX_GAP * 1e3:.0f} ms, left empty")
        if s["n_duplicate"] or s["n_backwards"]:
            q["issues"].append(f"{name}: {s['n_duplicate']} duplicate and {s['n_backwards']} backward time stamps, removed")
        if s["n_nonfinite"]:
            q["issues"].append(f"{name}: {s['n_nonfinite']} samples with non-finite values, removed")
        if abs(s["offset_median_ms"]) > MAX_CLOCK_OFFSET * 1e3:
            q["issues"].append(f"{name}: header clock is off by {s['offset_median_ms']:.1f} ms, bag times used")
    q["issues"] += [f"{n} x {e}" for e, n in d["errors"].items()]
    d["stream_dt"] = {}
    for name, topic in (("IMU, longest interval in each second", IMU_TOPIC), ("Joint states, longest interval in each second", JOINT_STATE_TOPIC),
                        ("tf, longest interval in each second", TF_TOPIC)):
        t = d["times"].get(topic, np.array([]))
        if len(t) > 2:
            s, dt = (t[1:] - d["start"]) * 1e-9, np.diff(t) * 1e-6
            b = s.astype(int)
            d["stream_dt"][name] = (np.unique(b) + 0.5, np.array([dt[b == k].max() for k in np.unique(b)]))
    q["base_frames"] = sorted({f"{a} -> {b}" for (t, a, b) in d["tf_pairs"] if a.strip("/") in ("odom", "map", "world")})
    q["tf_dynamic"] = sorted({f"{a} -> {b}" for (t, a, b) in d["tf_pairs"] if t == TF_TOPIC})
    q["odometry_topics"] = list(d["odom"])
    q["moving_commands"] = int(np.any(np.abs(d["ext"][:, 1:]) >= COMMAND_THRESHOLD, axis=1).sum())
    end = d["duration"]
    act = [((s - d["start"]) * 1e-9, v) for s, v in d["active"]]
    q["active_events"] = act
    q["active_s"] = sum((act[k + 1][0] if k + 1 < len(act) else end) - t for k, (t, v) in enumerate(act) if v)
    text = [m for _, _, _, m in d["log"]]
    q["overrun_messages"] = sum(m.startswith("Overrun detected") for m in text)
    q["log_errors"] = [m[:200] for _, lv, _, m in d["log"] if lv >= 40]
    q["guard_timeouts_logged"] = sum("went silent" in m for m in text)
    q["froze"] = bool(d.get("froze")) or any("out of domain" in m.lower() for m in text)
    if d["diag"]:
        flat = {k: v for _, (_, kv) in d["diag"].items() for k, v in kv.items()}
        q["diagnostics"] = {k: flat[k] for k in ("update_rate", "periodicity.average", "periodicity.standard_deviation",
                            "periodicity.min", "inference_controller.execution_time") if k in flat}
    if not q["moving_commands"]:
        q["issues"].append("no velocity command above the threshold: no tracking or transition metrics")
    return q


# ------------------------------------------------------------------ analysis of one bag
def analyse(d, q):
    """Compute all signals and metrics of one bag. Missing inputs lead to missing metrics, with a reason."""
    res = dict(quality=q, skipped=[], metrics={}, source=["not available"] * 3)
    mt = res["metrics"]
    sec = lambda s, key: ((s["bag"] if abs(q["streams"][key]["offset_median_ms"]) > MAX_CLOCK_OFFSET * 1e3 else s["head"])
                          - d["start"]) * 1e-9
    ref, cmp_, lat = M.build_reference(d["ext"], d["pol"], COMMAND_TIMEOUT)
    if q["moving_commands"]:
        tc, _, vc = M.changes(ref)
        on = np.any(np.abs(vc) >= COMMAND_THRESHOLD, axis=1)
        held = np.diff(np.r_[tc, d["duration"]])
        cmp_ |= dict(held_median_s=float(np.median(held[on])), n_levels=len(np.unique(np.round(vc[on], 2), axis=0)))
    mt["commands"] = cmp_
    res |= dict(ext=d["ext"], pol=d["pol"], ref=ref, latency=lat)
    src = {k: sec(d[k], k) for k in ("imu", "joint") if d[k] is not None}
    if not src:
        res["skipped"].append("everything except the command analysis: neither IMU nor joint states recorded")
        return res
    fs = float(round(q["streams"]["imu" if "imu" in src else "joint"]["rate_hz"]))
    t_end = max(v[-1] for v in src.values())
    grid = np.arange(min(v[0] for v in src.values()), t_end, 1 / fs)
    cmd = M.hold(ref, grid)
    moving = np.any(np.abs(cmd) >= COMMAND_THRESHOLD, axis=1)
    k = int(WALK_MARGIN * fs)
    walking = np.convolve(moving, np.ones(k + 1), "full")[: len(grid)] > 0
    res |= dict(fs=fs, t=grid, cmd=cmd, walking=walking)
    mt["time"] = dict(commanded_s=float(moving.sum() / fs), walking_s=float(walking.sum() / fs), standing_s=float((~walking).sum() / fs))
    y_raw = np.full((len(grid), 3), np.nan)
    source = ["not available"] * 3

    if "imu" in src:
        x = M.resample(src["imu"], d["imu"]["x"], grid, MAX_GAP)
        quat = x[:, :4] / np.linalg.norm(x[:, :4], axis=1, keepdims=True)
        gyro, force = x[:, 4:7], x[:, 7:10]
        rpy, rot, up = M.attitude(quat)
        lin = rot.apply(np.nan_to_num(force)) - [0, 0, M.G]  # gravity-compensated, world axes
        lin[~np.isfinite(x).all(1)] = np.nan
        gyro_f, lin_f = M.lowpass(gyro, fs, FILTER_CUTOFF, FILTER_ORDER), M.lowpass(lin, fs, FILTER_CUTOFF, FILTER_ORDER)
        jerk = M.derivative(lin_f, fs)
        res |= dict(rpy=rpy, gyro=gyro, gyro_f=gyro_f, force=force, lin=lin, lin_f=lin_f, jerk=jerk)
        mt["stability"] = {n: M.stability(rpy, gyro, gyro_f, force, lin_f, jerk, m) for n, m in
                           (("all", np.ones(len(grid), bool)), ("walking", walking), ("standing", ~walking))}
        tilt = np.degrees(np.abs(rpy[:, :2])).max(1)
        mt["reliability"] = dict(n_falls=len(M.blocks(np.nan_to_num(tilt) > FALL_ANGLE)), max_tilt_deg=float(np.nanmax(tilt)),
                                 max_tilt_time_s=float(grid[np.nanargmax(tilt)]),
                                 max_tilt_walking=bool(walking[np.nanargmax(tilt)]))
        mt["force_norm_mean"] = float(np.nanmean(np.linalg.norm(force, axis=1)))
        mt["jerk_cutoff"] = {str(c): M.rms(np.linalg.norm(M.derivative(M.lowpass(lin, fs, c), fs)[walking], axis=1))
                             for c in (10.0, 20.0, 40.0)} if walking.any() else {}
        res["runs"] = [dict(t0=float(grid[a]), duration=(b - a) / fs, **M.stability(rpy, gyro, gyro_f, force, lin_f, jerk, (grid >= grid[a]) & (grid <= grid[b - 1])))
                       for a, b in M.blocks(walking) if (b - a) / fs >= 1.0]
        y_raw[:, 2], source[2] = gyro[:, 2], "measured (gyro)"
    else:
        res["skipped"].append("attitude, angular velocity, acceleration, jerk, turn-rate tracking: no IMU data")

    legs, limits, names = {}, {}, d["names"]
    if "joint" in src:
        x = M.resample(src["joint"], d["joint"]["x"], grid, MAX_GAP)
        n = len(names)
        qj, qd, tau = x[:, :n], x[:, n:2 * n], x[:, 2 * n:]
        res |= dict(names=names, q=qj, qd=qd, tau=tau)
        if d["urdf"]:
            legs, limits = M.parse_legs(d["urdf"], names)
        res["joints"] = M.joint_metrics(names, qj, qd, tau, limits, walking, fs, FILTER_CUTOFF)
        res["limits"] = limits
        thigh = [i for i, nm in enumerate(names) if "thigh" in nm]
        if thigh:
            f, c, nr = M.stride_frequency(qd[:, thigh], M.blocks(walking), fs)
            mt["stride"] = dict(frequency_hz=f, correlation=c, n_runs=nr)
        mt["joint_totals"] = dict(
            vel_rms=M.rms(qd[walking]), acc_rms=float(np.sqrt(np.nanmean([j["acc_rms"] ** 2 for j in res["joints"]]))) if walking.any() else np.nan,
            effort_rms=M.rms(tau[walking]), vel_peak=float(np.nanmax(np.abs(qd))), effort_peak=float(np.nanmax(np.abs(tau))),
            n_jumps=sum(j["n_jumps"] or 0 for j in res["joints"]))
    else:
        res["skipped"].append("joint analysis and leg-kinematics velocity: no joint states")

    # base velocity: a recorded odometry topic if there is one, otherwise the leg-kinematics estimate
    if d["odom"]:
        topic = max(d["odom"], key=lambda k: len(d["odom"][k][0]))
        t, v = d["odom"][topic]
        y_raw[:, :2] = M.resample((t - d["start"]) * 1e-9, v[:, :2], grid, 0.1)
        source[:2] = [f"odometry ({topic})"] * 2
    elif len(legs) == 4 and "imu" in src:
        leg = M.leg_measurements(legs, qj, qd, tau, gyro, up, FOOT_FORCE_THRESHOLD)
        lin_body = rot.inv().apply(np.nan_to_num(lin))
        lin_body[~np.isfinite(lin).all(1)] = np.nan
        base = (FUSION_TIME, FOOT_OUTLIER_SPEED, FOOT_FORCE_THRESHOLD)
        # the first entry is used; the others show how much the result depends on the choice
        variants = {"as used": base, "T = 0.1 s": (0.1, *base[1:]), "T = 0.5 s": (0.5, *base[1:]),
                    "force 15 N": (*base[:2], 15.0), "force 30 N": (*base[:2], 30.0), "no outlier weighting": (base[0], 1e6, base[2])}
        est = M.fuse_velocity(leg, lin_body, gyro, fs, list(variants.values()))
        y_raw[:, :2] = est[0][:, :2]
        source[:2] = ["estimated (legs + accelerometer)"] * 2
        res |= dict(spread=leg["spread"], foot_force=leg["force"], wz_legs=leg["wz_legs"])
        mt["estimate"] = estimate_check(leg, est[0], gyro, walking, fs)
        sens = mt["estimate"]["sensitivity"] = {}
        for name, e in zip(variants, est):
            s = M.steady_segments(ref, grid, np.c_[M.lowpass(e[:, :2], fs, VELOCITY_FILTER_CUTOFF), np.zeros(len(grid))], t_end, CFG)
            sens[name] = {c: M.steady_summary(s, c, True).get("error_pct", np.nan) for c in ("vx", "vy")}
    else:
        res["skipped"].append("linear velocity: no odometry, and joint states, IMU and robot description are not all there")

    per_column = lambda cutoff: np.stack([M.lowpass(y_raw[:, c], fs, cutoff, FILTER_ORDER) for c in range(3)], 1)
    y, fast = per_column(VELOCITY_FILTER_CUTOFF), per_column(TRANSIENT_FILTER_CUTOFF)
    res |= dict(y=y, y_fast=fast, y_raw=y_raw, source=source)
    if not q["moving_commands"]:
        return res

    first = grid >= ref[0, 0]
    mt["tracking"], mt["steady"], mt["transitions"] = {}, {}, {}
    res["segments"] = M.steady_segments(ref, grid, y, t_end, CFG)
    res["transitions"] = M.transitions(ref, grid, y, t_end, CFG, fast=fast)
    if "qd" in res:
        rt = M.reaction_times(ref, grid, res["qd"], fs) * 1e3
        mt["reaction"] = dict(n=len(rt), median_ms=M.pct(rt, 50), min_ms=M.pct(rt, 0), max_ms=M.pct(rt, 100))
    beyond = np.abs(cmd) > np.array([TRAINED_RANGE[c] for c in M.COMPONENTS]) * 1.02
    mt["time"] |= {f"beyond_training_{c}_s": float(beyond[:, k].sum() / fs) for k, c in enumerate(M.COMPONENTS)}
    mt["time"]["beyond_training_s"] = float(beyond.any(1).sum() / fs)
    mt["command_max"] = {c: float(np.abs(cmd[:, k]).max()) for k, c in enumerate(M.COMPONENTS)}
    for c, name in enumerate(M.COMPONENTS):
        if not np.isfinite(y[:, c]).any():
            continue
        on = np.abs(cmd[:, c]) >= COMMAND_THRESHOLD
        mt["tracking"][name] = {
            "active": M.tracking_errors(y[on, c], cmd[on, c], fs, COMMAND_THRESHOLD),
            "active_raw": M.tracking_errors(y_raw[on, c], cmd[on, c], fs, COMMAND_THRESHOLD),
            "all": M.tracking_errors(y[first, c], cmd[first, c], fs, COMMAND_THRESHOLD),
            "other_axis": M.tracking_errors(y[moving & ~on, c], cmd[moving & ~on, c], fs, COMMAND_THRESHOLD)}
        mt["steady"][name] = M.steady_summary(res["segments"], name, True)
        mt["steady"][name + "_uncommanded"] = M.steady_summary(res["segments"], name, False)
        mt["transitions"][name] = M.transition_summary(res["transitions"], CFG, name) | dict(
            by_kind={kd: M.transition_summary(res["transitions"], CFG, name, kd) for kd in sorted({r["kind"] for r in res["transitions"]})})
    mt["sensitivity"] = dict(
        steady_exclude={str(e): {c: M.steady_summary(M.steady_segments(ref, grid, y, t_end, CFG, e), c, True) for c in M.COMPONENTS}
                        for e in (0.5, 0.8, 1.0, 1.3)},
        tolerance={str(s): {c: M.transition_summary(M.transitions(ref, grid, y, t_end, CFG, s, fast), CFG, c) for c in M.COMPONENTS}
                   for s in (0.5, 0.75, 1.0, 1.5)})
    return res


def estimate_check(leg, est, gyro, walking, fs):
    """How far the leg kinematics can be trusted, measured with signals they do not use."""
    a = M.lowpass(leg["wz_legs"], fs, 2.0)  # 2 Hz: the level counts here, not the single step
    b = M.lowpass(gyro[:, 2], fs, 2.0)
    ok = walking & np.isfinite(a) & np.isfinite(b)
    still = ~walking & np.isfinite(est).all(1)
    nan = dict(correlation=np.nan, slope=np.nan, rmse=np.nan)
    chk = dict(correlation=float(np.corrcoef(a[ok], b[ok])[0, 1]), slope=float(np.polyfit(b[ok], a[ok], 1)[0]),
               rmse=M.rms(a[ok] - b[ok])) if ok.sum() > fs else nan
    return chk | dict(standing_rms=M.rms(np.hypot(est[still, 0], est[still, 1])) if still.any() else np.nan,
                      foot_disagreement=M.rms(leg["spread"][walking]), coverage=leg["coverage"],
                      standing_vertical_force=float(np.nanmedian(leg["force"].sum(0)[~walking])) if (~walking).any() else np.nan)


# ------------------------------------------------------------------ output
def flatten(x, prefix=""):
    """Nested dict -> {'a.b.c': number}."""
    out = {}
    for k, v in x.items():
        if isinstance(v, dict):
            out |= flatten(v, f"{prefix}{k}.")
        elif isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            out[prefix + str(k)] = float(v)
    return out


def to_json(x):
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.generic,)):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else (str(x) if isinstance(x, Path) else x)


def save_bag(res, folder):
    """Write the intermediate results of one bag."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(to_json(res["metrics"]), indent=1))
    (folder / "quality.json").write_text(json.dumps(to_json(res["quality"]), indent=1))
    for key in ("transitions", "segments", "joints", "runs"):
        if res.get(key):
            pd.DataFrame(res[key]).to_csv(folder / f"{key}.csv", index=False, float_format="%.6g")
    arrays = {k: res[k].astype(np.float32) if res[k].dtype == float and k != "t" else res[k] for k in
              ("t", "cmd", "walking", "y", "y_fast", "y_raw", "rpy", "gyro", "gyro_f", "force", "lin_f", "jerk", "q", "qd", "tau", "foot_force",
               "ref", "ext", "pol") if isinstance(res.get(k), np.ndarray)}
    np.savez_compressed(folder / "signals.npz", **arrays)


def aggregate(flat):
    """Statistics over recordings: every recording has the same weight, however long it is."""
    rows = []
    for name in flat.index:
        v = flat.loc[name].dropna().to_numpy(float)
        if len(v) == 0:
            continue
        r = dict(metric=name, n_recordings=len(v), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else np.nan, median=np.median(v),
                 q25=np.percentile(v, 25), q75=np.percentile(v, 75), min=v.min(), max=v.max(), ci95_low=np.nan, ci95_high=np.nan)
        if len(v) >= 5:  # below that an interval over recordings would only look precise
            from scipy.stats import t as student
            h = student.ppf(0.975, len(v) - 1) * r["std"] / np.sqrt(len(v))
            r |= dict(ci95_low=r["mean"] - h, ci95_high=r["mean"] + h)
        rows.append(r)
    return pd.DataFrame(rows)


def quality_table(results, failed):
    rows = []
    for r in results:
        q = r["quality"]
        row = dict(id=r["id"], recording=q["recording"], start_utc=q["start"], duration_s=round(q["duration_s"], 3), messages=q["messages"])
        for t in KEY_TOPICS:
            i = q["topics"].get(t, {})
            row |= {f"{t} count": i.get("count", 0), f"{t} rate_hz": i.get("rate_hz"), f"{t} max_gap_s": i.get("max_dt_s")}
        for k, s in q["streams"].items():
            row |= {f"{k}_{a}": b for a, b in s.items()}
        row |= dict(controller_active_s=q["active_s"], moving_commands=q["moving_commands"], odometry=";".join(q["odometry_topics"]) or "none",
                    issues="; ".join(q["issues"] + r["skipped"]) or "none", used="yes")
        rows.append(row)
    rows += [dict(id="", recording=n, used="no", issues=f"could not be analysed: {e}") for n, e in failed]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="*", help="names, parts of names or patterns; default: all recordings")
    ap.add_argument("--bag-root", type=Path, default=BAG_ROOT)
    ap.add_argument("--output", type=Path, help="exact output folder; default: a new dated folder")
    ap.add_argument("--list", action="store_true", help="only show the recordings")
    ap.add_argument("--no-pdf", action="store_true", help="write report.tex but do not run LaTeX")
    args = ap.parse_args()
    bags = find_bags(args.bag_root)
    if not bags:
        sys.exit(f"No recordings (metadata.yaml) below {args.bag_root}")
    bags = select(bags, args.bags)
    if args.list:
        for b in bags:
            with Reader(b) as r:
                print(f"{b.name:45s} {r.duration * 1e-9:7.1f} s  {r.message_count:8d} messages")
        return
    out = args.output or OUTPUT_DIR / time.strftime("%Y%m%d_%H%M%S")
    if out.exists() and any(out.iterdir()):
        if not (out / "logs/analysis.log").exists():
            sys.exit(f"{out} is not empty and was not made by this script. Choose another folder.")
        for sub in ("figures", "tables", "processed", "scripts", "logs"):
            shutil.rmtree(out / sub, ignore_errors=True)
    for sub in ("figures/per_bag", "figures/aggregate", "tables", "processed/per_bag", "logs", "scripts"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", force=True,
                        handlers=[logging.FileHandler(out / "logs/analysis.log", "w"), logging.StreamHandler(sys.stdout)])
    logging.captureWarnings(True)
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    for f in [*HERE.glob("*.py"), HERE / "README.md", HERE / "requirements.txt"]:
        if f.exists():
            shutil.copy(f, out / "scripts" / f.name)
    if (HERE / "README.md").exists():
        shutil.copy(HERE / "README.md", out / "README.md")
    (out / "scripts/config_used.json").write_text(json.dumps(to_json(CONFIG | dict(BAG_ROOT=args.bag_root, OUTPUT_DIR=out)), indent=1))

    import generate_report
    import plotting

    results, failed = [], []
    for path in bags:
        rid = f"R{len(results) + 1}"
        LOG.info("%s = %s", rid, path.name)
        try:
            d = read_bag(path)
            q = inspect(d, path)
            for i in q["issues"]:
                LOG.warning("%s: %s", rid, i)
            res = analyse(d, q) | dict(id=rid, name=path.name, stream_dt=d["stream_dt"])
            for s in res["skipped"]:
                LOG.warning("%s: not computed: %s", rid, s)
            del d
            save_bag(res, out / "processed/per_bag" / path.name)
            res["figures"] = plotting.per_bag(res, out / "figures/per_bag" / path.name, CFG)
            res["curves"] = plotting.collect_curves(res)
            # keep only summaries in memory before the next bag is opened
            for k in ("t", "cmd", "walking", "y", "y_fast", "y_raw", "rpy", "gyro", "gyro_f", "force", "lin", "lin_f", "jerk", "q", "qd", "tau",
                      "foot_force", "spread", "wz_legs", "latency", "ext", "pol"):
                res.pop(k, None)
            results.append(res)
        except Exception as e:
            LOG.exception("%s failed, going on with the next recording", path.name)
            failed.append((path.name, f"{type(e).__name__}: {e}"))
    if not results:
        sys.exit("No recording could be analysed, see the log.")
    flat = pd.DataFrame({r["name"]: flatten(r["metrics"]) for r in results})
    flat.to_csv(out / "tables/per_bag_metrics.csv", index_label="metric", float_format="%.6g")
    agg = aggregate(flat)
    agg.to_csv(out / "tables/aggregate_metrics.csv", index=False, float_format="%.6g")
    quality_table(results, failed).to_csv(out / "tables/dataset_quality.csv", index=False, float_format="%.6g")
    figs = plotting.aggregate(results, out / "figures/aggregate", CFG)
    generate_report.write(results, failed, flat, agg.set_index("metric"), figs, out, CFG)
    LOG.info("report.tex written")
    if not args.no_pdf:
        if shutil.which("latexmk") is None:
            sys.exit("latexmk is not installed: report.tex is ready, the PDF is not.")
        r = subprocess.run(["latexmk", "-norc", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=logs/latex", "report.tex"], cwd=out, timeout=300,
                           capture_output=True, text=True)
        if r.returncode:
            LOG.error("LaTeX failed:\n%s", r.stdout[-3000:])
            sys.exit(1)
        shutil.copy(out / "logs/latex/report.pdf", out / "report.pdf")
        LOG.info("Report: %s", out / "report.pdf")
    if failed:
        LOG.warning("%d recording(s) failed: %s", len(failed), ", ".join(n for n, _ in failed))


if __name__ == "__main__":
    main()
