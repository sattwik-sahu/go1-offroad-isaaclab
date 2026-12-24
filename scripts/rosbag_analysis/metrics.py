"""Signal processing, leg kinematics and every metric of the report. No ROS and no plotting here.

Conventions: the body frame is the robot's trunk (x forward, y left, z up), SI units, angles in rad unless a
name ends in ``_deg``. The tracking error is always ``measured - commanded``.
"""

import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz, welch
from scipy.spatial.transform import Rotation

G = 9.81
COMPONENTS = ("vx", "vy", "wz")


# ------------------------------------------------------------------ helpers
def blocks(valid):
    """Return (start, stop) of every run of True values."""
    edge = np.flatnonzero(np.diff(np.r_[False, np.asarray(valid, bool), False].astype(int)))
    return list(zip(edge[::2], edge[1::2]))


def resample(t_src, x_src, grid, max_gap):
    """Interpolate linearly onto ``grid``. Samples inside gaps longer than ``max_gap`` stay NaN."""
    x_src = np.asarray(x_src, float).reshape(len(t_src), -1)
    ok = np.isfinite(x_src).all(1) & np.r_[True, np.diff(t_src) > 0]
    t, x = t_src[ok], x_src[ok]
    out = np.stack([np.interp(grid, t, x[:, k], left=np.nan, right=np.nan) for k in range(x.shape[1])], 1)
    for k in np.flatnonzero(np.diff(t) > max_gap):
        out[(grid > t[k]) & (grid < t[k + 1])] = np.nan
    return out


def lowpass(x, fs, cutoff, order=2):
    """Zero-phase Butterworth low-pass, applied to each gap-free block separately (forwards and backwards)."""
    x = np.asarray(x, float)
    y = np.full_like(x, np.nan)
    sos = butter(order, cutoff, fs=fs, output="sos")
    valid = np.isfinite(x).all(1) if x.ndim > 1 else np.isfinite(x)
    for a, b in blocks(valid):
        if b - a > 30:
            y[a:b] = sosfiltfilt(sos, x[a:b], axis=0)
    return y


def effective_cutoff(fs, cutoff, order=2):
    """-3 dB frequency after the forward-backward pass, which is lower than the design value."""
    w, h = sosfreqz(butter(order, cutoff, fs=fs, output="sos"), worN=np.linspace(0.01, cutoff, 4000), fs=fs)
    return float(w[np.argmax(np.abs(h) ** 2 <= 1 / np.sqrt(2))])


def filter_rise_time(fs, cutoff):
    """10-90 % rise time the filter gives a perfect step: the shortest rise time that can be observed."""
    y = lowpass(np.r_[np.zeros(int(4 * fs)), np.ones(int(4 * fs))], fs, cutoff)
    return float((np.argmax(y > 0.9) - np.argmax(y > 0.1)) / fs)


def rms(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if len(x) else np.nan


def pct(x, q):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


def bootstrap_median_ci(x, n=4000, seed=0):
    """95 % percentile bootstrap interval of the median. NaN below 8 observations."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan, np.nan
    m = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return tuple(float(v) for v in np.percentile(m, [2.5, 97.5]))


# ------------------------------------------------------------------ command reference
def build_reference(ext, pol, timeout):
    """Compare both command streams and build what the robot was actually asked to do.

    ``ext``/``pol`` are arrays (t, vx, vy, wz). A velocity command counts until the next message. When the
    external stream goes silent, the guard node publishes zeros; from then on the request is zero. Without a
    recorded policy topic the same rule is applied with ``timeout``.
    Returns (reference array, comparison dict, latency array).
    """
    if len(ext) == 0:
        return np.empty((0, 4)), dict(n_external=0, n_policy=len(pol)), np.array([])
    used = np.zeros(len(pol), bool)
    lat = np.full(len(ext), np.nan)
    for i, e in enumerate(ext):
        a, b = np.searchsorted(pol[:, 0], [e[0] - 0.02, e[0] + 0.1]) if len(pol) else (0, 0)
        cand = [k for k in range(a, b) if not used[k] and np.array_equal(pol[k, 1:], e[1:])]
        if cand:
            k = min(cand, key=lambda k: abs(pol[k, 0] - e[0]))
            used[k] = True
            lat[i] = pol[k, 0] - e[0]
    extra = pol[~used] if len(pol) else np.empty((0, 4))
    zero = ~np.any(extra[:, 1:], axis=1)
    if len(pol):
        insert = extra[zero]
    else:
        k = np.flatnonzero(np.diff(np.r_[ext[:, 0], np.inf]) > timeout)
        insert = np.c_[ext[k, 0] + timeout, np.zeros((len(k), 3))]
    ref = np.concatenate([ext, insert])
    ref = ref[np.argsort(ref[:, 0], kind="stable")]
    last = np.searchsorted(ext[:, 0], extra[zero, 0]) - 1
    silent = np.array([extra[zero][np.flatnonzero(last == k)[0], 0] - ext[k, 0] for k in np.unique(last) if k >= 0])
    moving = np.any(ext[:, 1:], axis=1)
    info = dict(
        n_external=len(ext), n_policy=len(pol), n_matched=int(np.isfinite(lat).sum()),
        n_unmatched_external=int(np.isnan(lat).sum()) if len(pol) else None,
        n_inserted_zero=int(zero.sum()), n_modified=int((~zero).sum()),
        n_timeouts=len(silent), timeout_median_s=float(np.median(silent)) if len(silent) else np.nan,
        n_explicit_zero=int((~moving).sum()),
        latency_median_ms=float(np.nanmedian(lat) * 1e3) if np.isfinite(lat).any() else np.nan,
        latency_p95_ms=pct(lat, 95) * 1e3, latency_max_ms=pct(lat, 100) * 1e3, latency_min_ms=pct(lat, 0) * 1e3,
    )
    return ref, info, lat


def hold(ref, grid):
    """Zero-order hold of the reference on the grid. Zero before the first message."""
    out = np.zeros((len(grid), 3))
    if len(ref):
        k = np.searchsorted(ref[:, 0], grid, side="right") - 1
        out[k >= 0] = ref[k[k >= 0], 1:]
    return out


def changes(ref, comp=None):
    """Return (times, values before, values after) of every change. ``comp=None``: any component changed."""
    v = np.r_[np.zeros((1, 3)), ref[:, 1:]]
    d = np.abs(np.diff(v, axis=0)) > 1e-6
    k = np.flatnonzero(d.any(1) if comp is None else d[:, comp])
    return ref[k, 0], v[k], v[k + 1]


# ------------------------------------------------------------------ leg kinematics
def parse_legs(urdf, joint_names):
    """Read geometry and limits of the four legs from the recorded robot description."""
    root = ET.fromstring(urdf)
    joints = {j.get("name"): j for j in root.findall("joint")}
    child_of = {j.find("child").get("link"): j for j in joints.values()}
    xyz = lambda j: np.array([float(v) for v in (j.find("origin").get("xyz") or "0 0 0").split()])
    legs, limits = {}, {}
    for leg in ("FL", "FR", "RL", "RR"):
        chain = [f"{leg}_{p}_joint" for p in ("hip", "thigh", "calf")]
        if any(n not in joints or n not in joint_names for n in chain) or f"{leg}_foot" not in child_of:
            continue
        # the sums below assume that frames are only shifted, not turned, against each other
        for j in [joints[n] for n in chain] + [child_of[f"{leg}_foot"]]:
            if any(abs(float(v)) > 1e-9 for v in (j.find("origin").get("rpy") or "0 0 0").split()):
                raise ValueError(f"{j.get('name')} has a rotated origin, which the leg kinematics do not support")
        sphere = next((s for s in root.iterfind(f"link[@name='{leg}_foot']/collision/geometry/sphere")), None)
        legs[leg] = dict(
            index=[joint_names.index(n) for n in chain],
            origin=[xyz(joints[n]) for n in chain] + [xyz(child_of[f"{leg}_foot"])],
            axis=[np.array([float(v) for v in joints[n].find("axis").get("xyz").split()]) for n in chain],
            radius=float(sphere.get("radius")) if sphere is not None else 0.0,
        )
    for n in joint_names:
        lim = joints[n].find("limit") if n in joints else None
        if lim is not None:
            limits[n] = {k: float(lim.get(k)) for k in ("lower", "upper", "velocity", "effort") if lim.get(k)}
    return legs, limits


def leg_state(leg, q, qd):
    """Return foot centre, Jacobian and angular velocity of the lower leg, relative to the trunk."""
    n = len(q)
    rot, p = Rotation.identity(n), np.zeros((n, 3))
    origin, axis = [], []
    for k in range(3):
        p = p + rot.apply(leg["origin"][k])
        axis.append(rot.apply(leg["axis"][k]))
        origin.append(p)
        rot = rot * Rotation.from_rotvec(q[:, k, None] * leg["axis"][k])
    p = p + rot.apply(leg["origin"][3])
    J = np.stack([np.cross(axis[k], p - origin[k]) for k in range(3)], 2)
    w = sum(axis[k] * qd[:, k, None] for k in range(3))
    return p, J, w


def leg_measurements(legs, q, qd, tau, gyro, up, force_threshold):
    """What every foot says about the trunk velocity, if its contact point stands still on the ground.

    The foot is a ball that rolls on the ground. A foot counts as loaded when its vertical force, computed from
    the motors' torque estimates, exceeds ``force_threshold``. ``wz_legs`` is the turn rate from the legs alone
    (no gyro z), to check the method against the gyro.
    """
    n = len(q)
    bad = ~np.isfinite(np.c_[q, qd, tau, gyro, up]).all(1)
    q, qd, tau, gyro, up = (np.nan_to_num(a) for a in (q, qd, tau, gyro, up))
    P, V, F = [], [], []
    for leg in legs.values():
        i = leg["index"]
        p, J, w = leg_state(leg, q[:, i], qd[:, i])
        force = -np.linalg.solve(J.transpose(0, 2, 1) + 1e-9 * np.eye(3), tau[:, i][:, :, None])[:, :, 0]
        r = -leg["radius"] * up
        V.append(np.einsum("nij,nj->ni", J, qd[:, i]) + np.cross(w, r))
        P.append(p + r)
        F.append((force * up).sum(1))
    P, V, F = np.array(P), np.array(V), np.array(F)
    load = (F > force_threshold).astype(float)
    cnt = load.sum(0)
    c = np.maximum(cnt, 1)
    mean = lambda a: (a * load).sum(0) / c
    per_foot = -(V + np.cross(gyro[None], P))
    spread = np.sqrt(sum(mean((per_foot[:, :, k] - mean(per_foot[:, :, k])) ** 2) for k in (0, 1)))
    spread[(cnt < 2) | bad] = np.nan
    # turn rate from legs only: least squares over the loaded feet
    g0 = np.c_[gyro[:, :2], np.zeros(n)]
    b = -(V + np.cross(g0[None], P))
    x, y = P[:, :, 0], P[:, :, 1]
    dx, dy = x - mean(x), y - mean(y)
    num = (load * ((b[:, :, 1] - mean(b[:, :, 1])) * dx - (b[:, :, 0] - mean(b[:, :, 0])) * dy)).sum(0)
    den = (load * (dx**2 + dy**2)).sum(0)
    ok = (cnt >= 2) & ~bad
    grid = np.arange(n, dtype=float)
    wz = np.interp(grid, grid[ok], (num / np.maximum(den, 1e-6))[ok]) if ok.sum() > 1 else np.full(n, np.nan)
    wz[bad] = np.nan
    coverage = float(np.mean(cnt[~bad] >= 1)) if (~bad).any() else np.nan
    return dict(per_foot=per_foot, force=F, n_loaded=cnt, spread=spread, wz_legs=wz, coverage=coverage, bad=bad)


def fuse_velocity(leg, lin_body, gyro, fs, variants):
    """Trunk velocity in the body frame: the accelerometer gives the fast changes, the loaded feet the level.

    Complementary filter, one sample after the other (it never looks ahead):
        v <- v + (a - w x v) dt                       a: acceleration without gravity
        v <- v + dt / T * weighted mean(v_foot - v)   weight 1 / (1 + |v_foot - v|^2 / s^2) for loaded feet
    The accelerometer is never integrated for longer than about ``T``. A foot that disagrees by much more than
    ``s`` (pushing off, swinging, slipping) loses influence. ``variants`` is a list of (T, s, force threshold);
    all are computed at once. Returns an array (variant, sample, 3).
    """
    T, s, thr = (np.array(a, float)[:, None] for a in zip(*variants))
    foot = leg["per_foot"].transpose(1, 0, 2)
    load = leg["force"].T[None] > thr[:, :, None]  # (variant, sample, foot)
    load = load.transpose(1, 0, 2).astype(float)
    acc, gyro = np.nan_to_num(lin_body), np.nan_to_num(gyro)
    bad = leg["bad"] | ~np.isfinite(lin_body).all(1)
    dt, n = 1 / fs, len(acc)
    out = np.full((n, len(T), 3), np.nan)
    v = np.zeros((len(T), 3))
    for k in range(n):
        if bad[k]:
            v[:] = 0  # start again after a gap
            continue
        wx, wy, wz = gyro[k]
        v = v + dt * (acc[k] - np.stack([wy * v[:, 2] - wz * v[:, 1], wz * v[:, 0] - wx * v[:, 2], wx * v[:, 1] - wy * v[:, 0]], 1))
        d = foot[k][None] - v[:, None]
        w = load[k] / (1 + (d * d).sum(2) / s**2)
        total = w.sum(1, keepdims=True)
        v = v + dt / T * (w[:, :, None] * d).sum(1) / np.maximum(total, 1e-9) * np.minimum(1, total)
        out[k] = v
    return out.transpose(1, 0, 2)


def reaction_times(ref, grid, qd, fs):
    """Time from a command until the legs move, for commands given while the robot stood still."""
    if len(ref) == 0:
        return np.array([])
    speed = np.abs(qd).mean(1)
    times, before, after = changes(ref)
    out = []
    for t0, a, b in zip(times, before, after):
        k = np.searchsorted(grid, t0)
        pre, post = speed[max(0, k - int(0.5 * fs)):k], speed[k:k + int(0.5 * fs)]
        if np.any(a) or not np.any(b) or len(pre) < 0.4 * fs or not np.nanmax(pre) < 0.2:
            continue
        if (post > 0.25).any():
            out.append(np.argmax(post > 0.25) / fs)
    return np.array(out)


# ------------------------------------------------------------------ tracking
def tracking_errors(y, r, fs, threshold):
    """All overall errors between measured ``y`` and commanded ``r``."""
    ok = np.isfinite(y)
    y, r = y[ok], r[ok]
    if len(y) == 0:
        return dict(n=0)
    e = y - r
    out = dict(n=len(e), mae=np.mean(np.abs(e)), rmse=rms(e), bias=np.mean(e), max_abs=np.max(np.abs(e)),
               median_abs=np.median(np.abs(e)), p95_abs=pct(np.abs(e), 95), iae=np.sum(np.abs(e)) / fs)
    on = np.abs(r) >= threshold
    if on.all():
        out["directional_bias"] = np.mean(np.sign(r) * e)
        out["nmae_pct"] = 100 * np.mean(np.abs(e)) / np.mean(np.abs(r))
    return {k: (int(v) if k == "n" else float(v)) for k, v in out.items()}


def steady_segments(ref, grid, y, t_end, cfg, exclude=None):
    """One row per component and constant command. The first ``exclude`` seconds never count, no matter
    whether the robot had settled, so a robot that fails to settle is not hidden."""
    exclude = cfg.STEADY_STATE_EXCLUDE if exclude is None else exclude
    if len(ref) == 0:
        return []
    times, _, after = changes(ref)
    rows = []
    for k, t0 in enumerate(times):
        t1 = times[k + 1] if k + 1 < len(times) else t_end
        m = (grid >= t0 + exclude) & (grid < t1)
        if not np.any(np.abs(after[k]) >= cfg.COMMAND_THRESHOLD) or m.sum() < cfg.STEADY_STATE_MIN / np.median(np.diff(grid)):
            continue
        for c, name in enumerate(COMPONENTS):
            v = y[m, c]
            if not np.isfinite(v).all():
                continue
            r = after[k, c]
            e = v - r
            active = abs(r) >= cfg.COMMAND_THRESHOLD
            rows.append(dict(component=name, t0=t0, t1=t1, command=r, active=active, n=int(m.sum()), mean=v.mean(),
                             std=v.std(), mae=np.abs(e).mean(), mse=np.mean(e**2), bias=e.mean(),
                             error_pct=100 * np.sign(r) * e.mean() / abs(r) if active else np.nan))
    return rows


def steady_summary(rows, name, active):
    """Pool the steady samples of one component within one recording, weighted by duration."""
    s = [r for r in rows if r["component"] == name and r["active"] == active]
    if not s:
        return dict(n_segments=0, n=0)
    w = np.array([r["n"] for r in s], float)
    avg = lambda key: float(np.average([r[key] for r in s], weights=w))
    out = dict(n_segments=len(s), n=int(w.sum()), mae=avg("mae"), rmse=avg("mse") ** 0.5, bias=avg("bias"),
               std=float(np.sqrt(np.average([r["std"] ** 2 for r in s], weights=w))))
    if active:
        out["error_pct"] = avg("error_pct")
        out["directional_bias"] = float(np.average([np.sign(r["command"]) * r["bias"] for r in s], weights=w))
    return out


def kind(a, b, eps):
    """Name of a transition from command ``a`` to command ``b``."""
    if abs(a) < eps:
        return "zero to motion"
    if abs(b) < eps:
        return "motion to zero"
    if a > 0 > b:
        return "positive to negative"
    if a < 0 < b:
        return "negative to positive"
    return "same direction"


def transitions(ref, grid, y, t_end, cfg, tolerance_scale=1.0, fast=None):
    """Evaluate every change of every velocity component. Nothing is dropped: ``status`` says what happened.

    ``y`` (gait averaged) decides settling, overshoot and errors. ``fast`` (lightly filtered) gives the times,
    because the heavier filter looks ahead and would make the robot seem to react before the command.
    """
    fast = y if fast is None else fast
    if len(ref) == 0:
        return []
    fs = 1 / np.median(np.diff(grid))
    any_t = changes(ref)[0]
    rows = []
    for c, name in enumerate(COMPONENTS):
        tol = cfg.SETTLING_TOLERANCE[name] * tolerance_scale
        times, before, after = changes(ref, c)
        for k, t0 in enumerate(times):
            r0, r1 = before[k, c], after[k, c]
            t1 = min(times[k + 1] if k + 1 < len(times) else t_end, t0 + cfg.TRANSITION_WINDOW, t_end)
            row = dict(component=name, t0=t0, command_from=r0, command_to=r1, kind=kind(r0, r1, cfg.COMMAND_THRESHOLD),
                       window=t1 - t0, others_changed=bool(np.any(np.abs(np.delete(after[k] - before[k], c)) > 1e-6)),
                       interrupted_by_other=bool(np.any((any_t > t0 + 1e-6) & (any_t < t1 - 1e-6))),
                       status="", delay=np.nan, t50=np.nan, rise=np.nan, settling=np.nan, overshoot_pct=np.nan,
                       peak_error=np.nan, iae=np.nan)
            rows.append(row)
            m = (grid >= t0) & (grid < t1)
            pre = (grid >= t0 - 0.1) & (grid < t0)
            v, step = y[m, c], r1 - r0
            if t1 - t0 < cfg.TRANSITION_MIN_WINDOW:
                row["status"] = "too short"
                continue
            if pre.sum() == 0 or not np.isfinite(v).all() or not np.isfinite(y[pre, c]).all():
                row["status"] = "data gap"
                continue
            y0 = y[pre, c].mean()
            if np.sign(step) * (r1 - y0) < 0.5 * abs(step):
                row["status"] = "previous motion not finished"  # robot had not reached the old command
                continue
            t = grid[m] - t0
            f0 = fast[pre, c].mean()
            s = (fast[m, c] - f0) / (r1 - f0)  # 0 = where the robot was, 1 = new command
            # first time above the level for at least 40 ms, so a single vibration does not count
            cross = [next((t[a] for a, b in blocks(s >= f) if b - a >= 0.04 * fs), np.nan) for f in (0.1, 0.5, 0.9)]
            row["delay"], row["t50"] = cross[0], cross[1]
            row["rise"] = cross[2] - cross[0]
            row["overshoot_pct"] = 100 * max(0.0, np.max(np.sign(step) * (v - r1))) / abs(step)
            row["peak_error"] = np.max(np.abs(v - r1))
            row["iae"] = np.sum(np.abs(v - r1)) / fs
            inside = np.abs(v - r1) <= tol
            settled = next((a for a, b in blocks(inside) if (b - a) / fs >= cfg.SETTLING_DWELL), None)
            if settled is not None:
                row["settling"] = t[settled]
                row["status"] = "settled"
            else:
                row["status"] = "not settled" if t1 - t0 >= cfg.SETTLING_MIN_WINDOW else "command too short to judge"
    return rows


def transition_summary(rows, cfg, component=None, kind_=None):
    """Counts, medians and quartiles. The success rate uses only commands held long enough to judge, also for
    successes: otherwise short successes would count and short failures would not."""
    s = [r for r in rows if (component is None or r["component"] == component) and (kind_ is None or r["kind"] == kind_)]
    use = [r for r in s if r["status"] in ("settled", "not settled", "command too short to judge")]
    judged = [r for r in use if r["window"] >= cfg.SETTLING_MIN_WINDOW]
    out = dict(n_total=len(s), n_used=len(use), n_judged=len(judged),
               n_settled=sum(r["status"] == "settled" for r in judged))
    out["success_pct"] = 100 * out["n_settled"] / len(judged) if judged else np.nan
    for key in ("delay", "t50", "rise", "settling", "overshoot_pct", "peak_error", "iae"):
        v = np.array([r[key] for r in (judged if key == "settling" else use)], float)
        v = v[np.isfinite(v)]
        out[key] = dict(n=len(v), median=pct(v, 50), q25=pct(v, 25), q75=pct(v, 75), min=pct(v, 0), max=pct(v, 100),
                        mean=float(v.mean()) if len(v) else np.nan, ci=bootstrap_median_ci(v))
    return out


def response_curves(rows, grid, y, kinds, component, span=(-0.2, 1.5), step=0.01):
    """Responses scaled to 0 = old command, 1 = new command. Ends where the command changed again."""
    c = COMPONENTS.index(component)
    tau = np.arange(*span, step)
    out = []
    for r in rows:
        if r["component"] == component and r["kind"] in kinds and r["status"] in (
                "settled", "not settled", "command too short to judge"):
            v = np.interp(r["t0"] + tau, grid, y[:, c])
            v = (v - r["command_from"]) / (r["command_to"] - r["command_from"])
            v[tau > r["window"]] = np.nan
            out.append(v)
    return tau, np.array(out).reshape(-1, len(tau))


# ------------------------------------------------------------------ stability, smoothness
def attitude(quat):
    """Roll, pitch, yaw (yaw without jumps) and rotation body -> world. NaN rows stay NaN."""
    ok = np.isfinite(quat).all(1) & (np.linalg.norm(np.nan_to_num(quat), axis=1) > 0.5)
    q = np.where(ok[:, None], quat, [0, 0, 0, 1.0])
    rot = Rotation.from_quat(q)
    ypr = rot.as_euler("ZYX")
    rpy = ypr[:, ::-1].copy()
    rpy[:, 2] = np.unwrap(rpy[:, 2])
    rpy[~ok] = np.nan
    up = rot.inv().apply([0, 0, 1.0])
    up[~ok] = np.nan
    return rpy, rot, up


def stability(rpy, gyro, gyro_f, force, lin_f, jerk, mask):
    """Attitude, angular velocity, acceleration and jerk over the samples in ``mask``."""
    m = mask & np.isfinite(rpy).all(1) & np.isfinite(jerk).all(1) & np.isfinite(gyro_f).all(1)
    if m.sum() < 2:
        return dict(n=int(m.sum()))
    d = np.degrees(rpy[m])
    out = dict(n=int(m.sum()))
    for k, a in enumerate(("roll", "pitch")):
        out |= {f"{a}_mean_deg": d[:, k].mean(), f"{a}_rms_deg": rms(d[:, k]), f"{a}_std_deg": d[:, k].std(),
                f"{a}_max_abs_deg": np.abs(d[:, k]).max(), f"{a}_p95_abs_deg": pct(np.abs(d[:, k]), 95)}
    for tag, w in (("raw", gyro[m]), ("filt", gyro_f[m])):
        out |= {f"gyro_rms_{a}_{tag}": rms(w[:, k]) for k, a in enumerate("xyz")}
        out[f"gyro_rollpitch_mean_{tag}"] = np.hypot(w[:, 0], w[:, 1]).mean()
        out[f"gyro_norm_p95_{tag}"] = pct(np.linalg.norm(w, axis=1), 95)
    for k, a in enumerate("xyz"):
        out[f"force_mean_{a}"] = force[m, k].mean()
        out[f"force_std_{a}"] = force[m, k].std()
        out[f"acc_std_{a}"] = lin_f[m, k].std()
    out["acc_vertical_rms"] = rms(lin_f[m, 2])
    out["acc_vertical_p95"] = pct(np.abs(lin_f[m, 2]), 95)
    j = np.linalg.norm(jerk[m], axis=1)
    out |= dict(jerk_rms=rms(j), jerk_mean_abs=j.mean(), jerk_peak=j.max())
    return {k: (v if k == "n" else float(v)) for k, v in out.items()}


def derivative(x, fs):
    """Central difference; NaN next to gaps."""
    return np.gradient(x, 1 / fs, axis=0)


# ------------------------------------------------------------------ joints
def joint_metrics(names, q, qd, tau, limits, walking, fs, cutoff):
    """One row per joint. RMS values while walking; ranges and peaks over the whole recording."""
    acc = derivative(lowpass(qd, fs, cutoff), fs)
    rows = []
    for k, n in enumerate(names):
        lim = limits.get(n, {})
        ok = np.isfinite(q[:, k]) & np.isfinite(qd[:, k])
        w = walking & ok
        jump = np.abs(np.diff(q[:, k]))
        # a real joint cannot move further between two samples than its top speed allows (with 50 % margin)
        n_jump = int(np.nansum(jump > 1.5 * lim["velocity"] / fs)) if "velocity" in lim else None
        mt = re.match(r"([A-Z]{2})_(\w+?)_joint", n)
        rows.append(dict(
            joint=n, leg=mt[1] if mt else "", part=mt[2] if mt else n, pos_min=np.nanmin(q[:, k]), pos_max=np.nanmax(q[:, k]),
            vel_rms=rms(qd[w, k]), vel_peak=np.nanmax(np.abs(qd[:, k])), effort_mean=np.nanmean(tau[w, k]) if w.any() else np.nan,
            effort_rms=rms(tau[w, k]), effort_peak=np.nanmax(np.abs(tau[:, k])), acc_rms=rms(acc[w, k]), n_jumps=n_jump,
            vel_peak_pct=100 * np.nanmax(np.abs(qd[:, k])) / lim["velocity"] if "velocity" in lim else np.nan,
            effort_peak_pct=100 * np.nanmax(np.abs(tau[:, k])) / lim["effort"] if "effort" in lim else np.nan,
            limit_margin=min(np.nanmin(q[:, k]) - lim["lower"], lim["upper"] - np.nanmax(q[:, k])) if "lower" in lim else np.nan))
    return rows


def stride_frequency(thigh_vel, runs, fs):
    """Dominant repetition rate of the thigh joints from their mean autocorrelation over the walking runs.

    Returns (frequency, peak correlation, number of runs). No foot-contact timing is derived from it.
    """
    lag = int(1.2 * fs)
    acf, weight = np.zeros(lag), 0.0
    n = 0
    for a, b in runs:
        x = thigh_vel[a:b]
        if b - a < 2 * lag or not np.isfinite(x).all():
            continue
        n += 1
        for k in range(x.shape[1]):
            z = x[:, k] - x[:, k].mean()
            full = np.correlate(z, z, "full")[len(z) - 1:][:lag] / (len(z) - np.arange(lag))
            acf += full * len(z)
            weight += np.mean(z**2) * len(z)
    if weight == 0:
        return np.nan, np.nan, 0
    acf /= weight
    lo = int(0.2 * fs)  # faster than 5 strides per second is not plausible for this robot
    k = lo + int(np.argmax(acf[lo:]))
    if k in (lo, lag - 1):
        return np.nan, np.nan, n
    return fs / k, float(acf[k]), n


def spectrum(x, fs, mask):
    """Welch spectrum over the longest gap-free part of ``mask``."""
    b = max(blocks(mask & np.isfinite(x)), key=lambda s: s[1] - s[0], default=None)
    if b is None or b[1] - b[0] < 512:
        return np.array([]), np.array([])
    return welch(x[b[0]:b[1]], fs, nperseg=min(1024, b[1] - b[0]))
