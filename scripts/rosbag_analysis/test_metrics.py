"""Checks the metrics on signals whose correct answer is known. Run: .venv/bin/python test_metrics.py"""

from types import SimpleNamespace

import numpy as np

import metrics as M

CFG = SimpleNamespace(
    COMMAND_THRESHOLD=0.05, SETTLING_TOLERANCE=dict(vx=0.1, vy=0.1, wz=0.1), SETTLING_DWELL=0.3, TRANSITION_WINDOW=3.0,
    TRANSITION_MIN_WINDOW=0.3, SETTLING_MIN_WINDOW=1.0, STEADY_STATE_EXCLUDE=0.8, STEADY_STATE_MIN=0.3)
FS = 500.0


def first_order(gain, tau=0.2, dead=0.1, hold=2.0):
    """Step of 1.0 at t = 1 s, back to 0 at t = 1 + hold, followed by a first-order system with dead time."""
    t = np.arange(0, 6, 1 / FS)
    ref = np.array([[1.0, 0, 0, 1.0], [1.0 + hold, 0, 0, 0.0]])
    y = np.zeros((len(t), 3))
    a, b = np.clip(t - 1 - dead, 0, None), np.clip(t - 1 - hold - dead, 0, None)
    y[:, 2] = gain * ((1 - np.exp(-a / tau)) - (1 - np.exp(-b / tau)))
    return t, ref, y


def test_step_response():
    t, ref, y = first_order(1.0)
    r = M.transitions(ref, t, y, 6.0, CFG)
    assert [x["kind"] for x in r] == ["zero to motion", "motion to zero"]
    assert abs(r[0]["delay"] - (0.1 + 0.2 * np.log(1 / 0.9))) < 0.005
    assert abs(r[0]["rise"] - 0.2 * np.log(9)) < 0.005
    assert abs(r[0]["settling"] - (0.1 + 0.2 * np.log(10))) < 0.005
    assert r[0]["overshoot_pct"] < 1e-6 and r[0]["status"] == "settled"
    assert abs(r[0]["iae"] - 0.3) < 0.005  # dead time + time constant


def test_failure_is_reported():
    t, ref, y = first_order(0.8)  # never reaches the command
    r = M.transitions(ref, t, y, 6.0, CFG)[0]
    assert r["status"] == "not settled" and np.isnan(r["settling"]) and np.isnan(r["rise"])
    t, ref, y = first_order(0.8, hold=0.6)
    assert M.transitions(ref, t, y, 6.0, CFG)[0]["status"] == "command too short to judge"
    t, ref, y = first_order(0.8)
    s = M.steady_summary(M.steady_segments(ref, t, y, 6.0, CFG), "wz", True)
    assert abs(s["error_pct"] + 20) < 0.5 and s["n_segments"] == 1


def test_reference_uses_guard_timeout():
    ext = np.array([[1.0, 0.5, 0, 0], [1.1, 0.5, 0, 0], [3.0, 0.5, 0, 0]])
    pol = np.array([[0.5, 0, 0, 0], [1.001, 0.5, 0, 0], [1.101, 0.5, 0, 0], [1.65, 0, 0, 0], [1.75, 0, 0, 0], [3.001, 0.5, 0, 0]])
    ref, info, _ = M.build_reference(ext, pol, 0.5)
    assert info["n_matched"] == 3 and info["n_modified"] == 0 and info["n_timeouts"] == 1
    assert np.allclose(M.hold(ref, np.array([0.7, 1.5, 2.0, 3.2]))[:, 0], [0, 0.5, 0, 0.5])
    ref, _, _ = M.build_reference(ext, np.empty((0, 4)), 0.5)  # no policy topic recorded
    assert np.allclose(M.hold(ref, np.array([1.5, 2.0]))[:, 0], [0.5, 0])


def test_gap_is_not_bridged():
    t = np.r_[np.arange(0, 1, 0.002), np.arange(1.5, 2.5, 0.002)]
    g = np.arange(0, 2.5, 0.002)
    x = M.resample(t, t, g, 0.02)[:, 0]
    assert np.isnan(x[(g > 1.0) & (g < 1.5)]).all() and np.isfinite(x[g < 0.99]).all()
    assert np.isnan(M.lowpass(x, FS, 5)[(g > 1.0) & (g < 1.5)]).all()


def make_leg():
    return dict(index=[0, 1, 2], radius=0.02, origin=[np.array(v, float) for v in
                ([0.1881, 0.04675, 0], [0, 0.08, 0], [0, 0, -0.213], [0, 0, -0.213])],
                axis=[np.array(v, float) for v in ([1, 0, 0], [0, 1, 0], [0, 1, 0])])


def test_kinematics():
    """Jacobian against finite differences, and the velocity of a trunk that moves over fixed feet."""
    leg, rng = make_leg(), np.random.default_rng(0)
    q, qd = rng.uniform([-0.3, 0.5, -2], [0.3, 1.2, -1.2], (50, 3)), rng.normal(size=(50, 3))
    p, J, _ = M.leg_state(leg, q, qd)
    p2 = M.leg_state(leg, q + 1e-6 * qd, qd)[0]
    assert np.allclose((p2 - p) / 1e-6, np.einsum("nij,nj->ni", J, qd), atol=1e-4)

    legs, truth, gyro = {}, np.array([0.5, -0.2, 0.05]), np.tile([0.1, -0.2, 0.8], (50, 1))
    Q, QD, T = np.zeros((50, 12)), np.zeros((50, 12)), np.zeros((50, 12))
    up = np.tile([0, 0, 1.0], (50, 1))
    for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        l = make_leg()
        l["index"] = [3 * k, 3 * k + 1, 3 * k + 2]
        l["origin"][0] = l["origin"][0] * [sx, sy, 1]
        l["origin"][1] = l["origin"][1] * [1, sy, 1]
        legs[str(k)] = l
        p, J, _ = M.leg_state(l, q, qd)
        # joint speeds for which the contact point stands still while the trunk moves, incl. rolling of the foot
        cols = []
        for j in range(3):
            e = np.zeros((50, 3)); e[:, j] = 1
            _, Je, w = M.leg_state(l, q, e)
            cols.append(Je[:, :, j] + np.cross(w, -0.02 * up))
        A = np.stack(cols, 2)
        rhs = -(truth + np.cross(gyro, p - 0.02 * up))
        Q[:, l["index"]] = q
        QD[:, l["index"]] = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
        T[:, l["index"]] = -np.einsum("nji,nj->ni", J, np.tile([0, 0, 35.0], (50, 1)))  # 35 N on every foot
    o = M.leg_measurements(legs, Q, QD, T, gyro, up, 20.0)
    assert np.allclose(o["per_foot"], truth, atol=1e-6) and np.allclose(o["wz_legs"], 0.8, atol=1e-6)
    assert np.allclose(o["force"], 35, atol=1e-3)


def test_fusion_follows_truth():
    """A speed-up of 2 m/s^2 to 0.5 m/s. One foot of four slips and reports nonsense, the accelerometer is off by 0.05."""
    n = 1500
    t = np.arange(n) / FS
    v = np.zeros((n, 3)); v[:, 0] = np.clip((t - 1) * 2, 0, 0.5)
    acc = np.zeros((n, 3)); acc[:, 0] = np.gradient(v[:, 0], 1 / FS) + 0.05
    foot = np.repeat(v[None], 4, 0); foot[3, :, 0] += 3.0
    leg = dict(per_foot=foot, force=np.full((4, n), 40.0), bad=np.zeros(n, bool))
    e = M.fuse_velocity(leg, acc, np.zeros((n, 3)), FS, [(0.2, 0.3, 20.0)])[0]
    assert np.abs(e[:, 0] - v[:, 0]).max() < 0.03 and np.abs(e[:, 1:]).max() < 1e-9


def test_gravity_is_removed():
    quat = np.tile(np.array([0, np.sin(0.1), 0, np.cos(0.1)]), (20, 1))  # pitched by 0.2 rad, at rest
    rpy, rot, up = M.attitude(quat)
    assert np.allclose(rpy[:, 1], 0.2) and np.allclose(rot.apply(up * M.G) - [0, 0, M.G], 0)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
