"""All figures of the report, saved as vector PDFs. Every function returns the files it wrote."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import metrics as M

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# fixed order that stays distinguishable with colour-blindness; never reused for a ninth series
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA = COLORS[:3]
NAMES = dict(vx="Forward velocity $v_x$", vy="Lateral velocity $v_y$", wz="Turn rate $\\omega_z$")
UNITS = dict(vx="m/s", vy="m/s", wz="rad/s")
WIDTH = 6.5  # inches, the text width of the report
PAGE = 75.0  # s per timeline figure, so that single commands stay visible

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 2.2,
    "pdf.fonttype": 42, "figure.constrained_layout.use": True, "svg.hashsalt": "go1", "axes.titlelocation": "left"})


def color(k):
    return COLORS[k] if k < len(COLORS) else "#9c9c9c"


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    return path


def legend_above(fig, ax, n=4):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncols=n)


def pages(t):
    n = max(1, int(np.ceil((t[-1] - t[0]) / PAGE)))
    return [(k * PAGE, min((k + 1) * PAGE, t[-1])) if n > 1 else (0, t[-1]) for k in range(n)]


def binned(t, x, width, f):
    """Apply ``f`` to consecutive windows, so that long signals stay readable."""
    k = max(1, int(round(width * (len(t) - 1) / (t[-1] - t[0]))))
    n = len(t) // k
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # windows without data give NaN, which leaves a gap in the line
            return t[:n * k].reshape(n, k).mean(1), f(x[:n * k].reshape(n, k))


def shade(ax, t, walking):
    for a, b in M.blocks(walking):
        ax.axvspan(t[a], t[b - 1], color="#f1f1f1", lw=0, zorder=0)


def per_bag(r, folder, cfg):
    figs = {}
    if "t" not in r:
        return figs
    t, cmd, walking, y = r["t"], r["cmd"], r["walking"], r["y"]
    figs["commands"], figs["tracking"] = [], []
    for k, (a, b) in enumerate(pages(t)):
        fig, ax = plt.subplots(3, 1, figsize=(WIDTH, 4.0), sharex=True)
        for c, n in enumerate(M.COMPONENTS):
            pol = r["pol"] if len(r["pol"]) else r["ref"]
            if len(pol):
                ax[c].step(np.r_[pol[:, 0], t[-1]], np.r_[pol[:, c + 1], pol[-1, c + 1]], where="post", color=BLUE,
                           label="policy/cmd_vel (held until next message)")
            ax[c].plot(r["ext"][:, 0], r["ext"][:, c + 1], ".", ms=3, color=ORANGE, label="cmd_vel messages")
            ax[c].set(title=NAMES[n], ylabel=UNITS[n], xlim=(a, b))
        ax[-1].set_xlabel("Time since start of recording [s]")
        legend_above(fig, ax[0])
        figs["commands"].append(save(fig, folder, f"commands_{k + 1}"))
        if np.isfinite(y).any():
            fig, ax = plt.subplots(3, 1, figsize=(WIDTH, 4.4), sharex=True)
            m = (t >= a) & (t <= b)
            for c, n in enumerate(M.COMPONENTS):
                ax[c].plot(t[m], cmd[m, c], color=MUTED, lw=1.0, label="commanded")
                ax[c].plot(t[m][::5], y[m, c][::5], color=BLUE, label="robot")
                ax[c].set(title=f"{NAMES[n]}, {r['source'][c]}", ylabel=UNITS[n], xlim=(a, b))
            ax[-1].set_xlabel("Time since start of recording [s]")
            legend_above(fig, ax[0])
            figs["tracking"].append(save(fig, folder, f"tracking_{k + 1}"))

    if r.get("segments"):
        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
        for c, n in enumerate(M.COMPONENTS):
            s = [q for q in r["segments"] if q["component"] == n]
            lim = 1.15 * max([0.1] + [abs(q["command"]) for q in s] + [abs(q["mean"]) + q["std"] for q in s])
            ax[c].plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8, label="perfect tracking")
            ax[c].errorbar([q["command"] for q in s], [q["mean"] for q in s], [q["std"] for q in s], fmt="o", ms=4, color=BLUE, lw=0.9,
                           mec="white", mew=0.5, label="one steady segment, mean ± std")
            ax[c].set(title=NAMES[n], xlabel=f"commanded [{UNITS[n]}]", ylabel=f"robot [{UNITS[n]}]", xlim=(-lim, lim), ylim=(-lim, lim))
        legend_above(fig, ax[0])
        figs["steady"] = save(fig, folder, "steady_state")

    if r.get("transitions"):
        fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 3.6), sharex=True)
        for c, n in enumerate(M.COMPONENTS):
            for row, kd in enumerate(("zero to motion", "motion to zero")):
                # the transition with the middle t50 of those with at least 0.6 s, so the choice is not ours
                s = sorted((q for q in r["transitions"] if q["component"] == n and q["kind"] == kd and np.isfinite(q["t50"])
                            and q["window"] >= 0.6), key=lambda q: q["t50"])
                ax[row, c].set_title(NAMES[n] if row == 0 else "")
                ax[row, 0].set_ylabel(("start" if row == 0 else "stop") + " [m/s or rad/s]")
                if not s:
                    ax[row, c].text(0.5, 0.5, "no such transition", ha="center", transform=ax[row, c].transAxes, color=MUTED)
                    continue
                q = s[(len(s) - 1) // 2]
                m = (t >= q["t0"] - 0.4) & (t <= q["t0"] + min(q["window"], 1.6))
                ax[row, c].plot(t[m] - q["t0"], cmd[m, c], color=MUTED, lw=1, label="commanded")
                ax[row, c].plot(t[m] - q["t0"], r["y_fast"][m, c], color="#a9cdf5", lw=0.9, label=f"robot, {cfg.TRANSIENT_FILTER_CUTOFF:.0f} Hz")
                ax[row, c].plot(t[m] - q["t0"], y[m, c], color=BLUE, label=f"robot, {cfg.VELOCITY_FILTER_CUTOFF:.0f} Hz")
                ax[row, c].annotate(f"t = {q['t0']:.1f} s", (0.98, 0.5), xycoords="axes fraction", ha="right", color=MUTED, fontsize=7)
        for a in ax[1]:
            a.set_xlabel("Time after the command [s]")
        src = next((a for a in ax.flat if a.get_legend_handles_labels()[0]), None)
        if src is not None:
            legend_above(fig, src)
        figs["steps"] = save(fig, folder, "step_responses")
        figs["steps_all"] = response_figure([(r["id"], collect_curves(r))], folder, "step_responses_aggregate")

    lines = lambda ax, x, w=0.1: ax.plot(*binned(t, x, w, lambda v: v.mean(1)), color=BLUE, lw=0.9)
    if "rpy" in r:
        fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 2.9), sharex=True)
        for k, n in enumerate(("Roll", "Pitch")):
            shade(ax[k], t, walking)
            d = np.degrees(r["rpy"][:, k])
            ax[k].plot(t[::5], d[::5], color=BLUE, lw=0.7)
            ax[k].axhline(np.nanmean(d), color=MUTED, lw=0.9, ls="--")
            ax[k].set(title=n, ylabel="deg", xlim=(0, t[-1]))
        ax[-1].set_xlabel("Time since start of recording [s]")
        figs["attitude"] = save(fig, folder, "attitude")

        def band_figure(raw, filt, labels, unit, name):
            fig, ax = plt.subplots(3, 1, figsize=(WIDTH, 4.0), sharex=True)
            for k in range(3):
                shade(ax[k], t, walking)
                for x, col, lab in ((raw, "#f9bfa0", "raw"), (filt, BLUE, f"{cfg.FILTER_CUTOFF:.0f} Hz low-pass")):
                    tt, lo = binned(t, x[:, k], 0.25, lambda v: np.percentile(v, 5, axis=1))
                    _, hi = binned(t, x[:, k], 0.25, lambda v: np.percentile(v, 95, axis=1))
                    ax[k].fill_between(tt, lo, hi, color=col, lw=0, alpha=0.9 if lab == "raw" else 0.75, label=lab)
                ax[k].set(title=labels[k], ylabel=unit, xlim=(0, t[-1]))
            ax[-1].set_xlabel("Time since start of recording [s]")
            legend_above(fig, ax[0])
            return save(fig, folder, name)

        figs["gyro"] = band_figure(r["gyro"], r["gyro_f"], ["About x (rolling)", "About y (pitching)", "About z (turning)"], "rad/s", "angular_velocity")
        figs["acceleration"] = band_figure(r["lin"], r["lin_f"], ["x, horizontal", "y, horizontal", "z, vertical"], "m/s²", "acceleration")

    if "qd" in r:
        legs = sorted({j["leg"] for j in r["joints"]})
        for key, x, unit in (("joint_velocity", r["qd"], "rad/s"), ("joint_effort", r["tau"], "Nm (est.)")):
            if not np.isfinite(x).any():
                continue
            fig, ax = plt.subplots(len(legs), 1, figsize=(WIDTH, 1.15 * len(legs) + 0.5), sharex=True, sharey=True, squeeze=False)
            for a, leg in zip(ax[:, 0], legs):
                shade(a, t, walking)
                for j in sorted(r["joints"], key=lambda j: {"hip": 0, "thigh": 1, "calf": 2}.get(j["part"], 3)):
                    if j["leg"] == leg:
                        k = r["names"].index(j["joint"])
                        tt, v = binned(t, x[:, k], 0.5, lambda v: np.sqrt(np.mean(v**2, axis=1)))
                        parts = ["hip", "thigh", "calf"]
                        a.plot(tt, v, color=color(parts.index(j["part"]) if j["part"] in parts else 3), label=j["part"], lw=0.9)
                a.set(title=f"Leg {leg}", ylabel=unit, xlim=(0, t[-1]))
                a.set_ylim(bottom=0)
            ax[-1, 0].set_xlabel("Time since start of recording [s]")
            legend_above(fig, ax[0, 0])
            figs[key] = save(fig, folder, key)

    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3))
    ax[0].hist(np.diff(r["ext"][:, 0]) if len(r["ext"]) > 1 else [], bins=np.geomspace(0.005, 60, 36), color=BLUE)
    ax[0].axvline(cfg.COMMAND_TIMEOUT, color=MUTED, ls="--", lw=0.9)
    ax[0].set(xscale="log", title="cmd_vel intervals", xlabel="s (dashed: guard timeout)", ylabel="messages")
    if "gyro" in r:
        for k, (x, n) in enumerate(((r["lin"][:, 2], "vertical"), (r["lin"][:, 0], "horizontal x"))):
            f, p = M.spectrum(x, r["fs"], walking)
            if len(f):
                ax[1].loglog(f[1:], p[1:], color=color(k), label=n)
        ax[1].axvline(cfg.FILTER_CUTOFF, color=MUTED, ls="--", lw=0.9)
        ax[1].set(title="Acceleration, walking", xlabel="Hz (dashed: filter)", ylabel="(m/s²)²/Hz")
        if ax[1].get_legend_handles_labels()[0]:
            ax[1].legend()
        f, p = M.spectrum(r["gyro"][:, 2], r["fs"], walking)
        if len(f):
            ax[2].loglog(f[1:], p[1:], color=BLUE)
        ax[2].axvline(cfg.VELOCITY_FILTER_CUTOFF, color=MUTED, ls="--", lw=0.9)
        ax[2].set(title="Turn rate, walking", xlabel="Hz (dashed: filter)", ylabel="(rad/s)²/Hz")
    figs["quality"] = save(fig, folder, "signal_quality")

    times = r.get("stream_dt", {})
    if times:
        fig, ax = plt.subplots(len(times), 1, figsize=(WIDTH, 1.1 * len(times) + 0.4), sharex=True, squeeze=False)
        for a, (n, (tt, dt)) in zip(ax[:, 0], times.items()):
            a.plot(tt, dt, color=BLUE, lw=0.8)
            a.set(title=n, ylabel="ms", xlim=(0, t[-1]))
            a.set_ylim(bottom=0)
        ax[-1, 0].set_xlabel("Time since start of recording [s]")
        figs["gaps"] = save(fig, folder, "timestamp_gaps")
    return figs


# ------------------------------------------------------------------ across recordings
def collect_curves(r):
    """Scaled step responses and error distributions: small enough to keep for every recording."""
    if not r.get("transitions"):
        return {}
    out = {}
    for c, n in enumerate(M.COMPONENTS):
        for kd in ("zero to motion", "motion to zero"):
            out[n, kd] = M.response_curves(r["transitions"], r["t"], r["y_fast"], (kd,), n)
        on = (np.abs(r["cmd"][:, c]) >= 1e-3) & np.isfinite(r["y"][:, c])
        out[n, "error"] = np.percentile(np.abs(r["y"][on, c] - r["cmd"][on, c]), np.linspace(0, 100, 201)) if on.any() else None
    return out


def response_figure(items, folder, name):
    """Median and quartiles of all scaled step responses."""
    items = [(n, c) for n, c in items if c]
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 3.6), sharex=True, sharey="row")
    for c, n in enumerate(M.COMPONENTS):
        for row, kd in enumerate(("zero to motion", "motion to zero")):
            a = ax[row, c]
            a.plot([-0.2, 0, 0, 1.5], [0, 0, 1, 1], color=MUTED, lw=0.9, label="command")
            counts = []
            for k, (rid, cur) in enumerate(items):
                tau, y = cur[n, kd]
                # a median of fewer than 3 curves would only show single events
                enough = np.isfinite(y).sum(0) >= 3
                counts.append(f"{rid}: {len(y)}")
                if not enough.any():
                    continue
                q = np.full((3, len(tau)), np.nan)
                q[:, enough] = np.nanpercentile(y[:, enough], [25, 50, 75], axis=0)
                a.fill_between(tau, q[0], q[2], color=color(k), alpha=0.18, lw=0)
                a.plot(tau, q[1], color=color(k), label=f"{rid}, median and middle half")
            a.set_title(NAMES[n] if row == 0 else "")
            a.annotate("n = " + ", ".join(counts) if len(items) > 1 else "n = " + counts[0].split(": ")[1], (0.98, 0.06), xycoords="axes fraction",
                       ha="right", fontsize=7, color=MUTED)
            a.set(xlim=(-0.2, 1.5))
        ax[1, c].set_xlabel("Time after the command [s]")
    ax[0, 0].set_ylabel("start: share of the step")
    ax[1, 0].set_ylabel("stop: share of the step")
    src = max(ax.flat, key=lambda a: len(a.get_legend_handles_labels()[0]))
    legend_above(fig, src)
    return save(fig, folder, name)


def boxes(ax, data, labels, unit, title):
    """Box = middle half, line = median, whiskers = full range, dots = single values."""
    full = [(i, np.array(d, float)) for i, d in enumerate(data) if len(d)]
    for i, d in full:
        if len(d) >= 5:
            ax.boxplot([d], positions=[i], widths=0.5, whis=(0, 100), showfliers=False, patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor="#cfe3fa", edgecolor=BLUE, lw=0.8), medianprops=dict(color=BLUE, lw=1.6),
                       whiskerprops=dict(color=BLUE, lw=0.8), capprops=dict(color=BLUE, lw=0.8))
        ax.plot(i + np.random.default_rng(0).uniform(-0.13, 0.13, len(d)), d, ".", ms=3, color=INK, alpha=0.45, mew=0)
    ax.set_xticks(range(len(data)), [f"{l}\nn={len(d)}" for l, d in zip(labels, data)], fontsize=7)
    ax.set(title=title, ylabel=unit, xlim=(-0.6, len(data) - 0.4))
    ax.grid(axis="x", visible=False)


KEY = [  # metric name, label, unit, factor
    ("tracking.vx.active.mae", "Forward error (MAE)", "m/s"), ("tracking.vy.active.mae", "Lateral error (MAE)", "m/s"),
    ("tracking.wz.active.mae", "Turn-rate error (MAE)", "rad/s"), ("transitions.wz.t50.median", "Turn rate: t50", "s"),
    ("stability.walking.roll_std_deg", "Roll, std", "deg"), ("stability.walking.pitch_std_deg", "Pitch, std", "deg"),
    ("stability.walking.gyro_rollpitch_mean_filt", "Roll-pitch rate", "rad/s"),
    ("stability.walking.acc_vertical_rms", "Vertical acc., RMS", "m/s²"), ("stability.walking.jerk_rms", "Jerk, RMS", "m/s³"),
    ("joint_totals.vel_rms", "Joint speed, RMS", "rad/s"), ("joint_totals.effort_rms", "Joint effort, RMS", "Nm (est.)"),
    ("joint_totals.acc_rms", "Joint acc., RMS", "rad/s²")]


def dig(d, path):
    for k in path.split("."):
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return np.nan if isinstance(d, dict) or d is None else float(d)


def aggregate(results, folder, cfg):
    figs = {}
    ids = [r["id"] for r in results]
    n = len(ids)
    fig, ax = plt.subplots(3, 4, figsize=(WIDTH, 5.0))
    for a, (key, label, unit) in zip(ax.flat, KEY):
        v = np.array([dig(r["metrics"], key) for r in results])
        a.bar(range(n), np.nan_to_num(v), width=min(0.55, 0.2 * n), color=BLUE)
        for i, x in enumerate(v):
            a.annotate(f"{x:.3g}" if np.isfinite(x) else "n/a", (i, np.nan_to_num(x)), ha="center", va="bottom", fontsize=6.5 if n < 9 else 5)
        a.set_xticks(range(n), ids)
        a.set_title(label, fontsize=7.5)
        a.set_ylabel(unit, fontsize=7)
        a.set_xlim(-0.6, n - 0.4)
        a.margins(y=0.15)
        a.grid(axis="x", visible=False)
    figs["bars"] = save(fig, folder, "metrics_per_recording")

    with_steps = [r for r in results if r.get("transitions")]
    if with_steps:
        fig, ax = plt.subplots(4, 3, figsize=(WIDTH, 7.2))
        for c, name in enumerate(M.COMPONENTS):
            for row, (key, label, unit) in enumerate((("delay", "response delay", "s"), ("rise", "rise time", "s"), ("settling", "settling time", "s"),
                                                      ("overshoot_pct", "overshoot", "% of step"))):
                data = []
                for r in with_steps:
                    s = [q for q in r["transitions"] if q["component"] == name and np.isfinite(q[key])
                         and (key != "settling" or q["window"] >= cfg.SETTLING_MIN_WINDOW)]
                    data.append([q[key] for q in s])
                boxes(ax[row, c], data, [r["id"] for r in with_steps], unit if c == 0 else "", f"{name.replace('vx', '$v_x$').replace('vy', '$v_y$').replace('wz', '$ω_z$')}: {label}")
        figs["transients"] = save(fig, folder, "transient_boxplots")
        figs["response"] = response_figure([(r["id"], r["curves"]) for r in with_steps], folder, "response_curves")

        fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True)
        for c, name in enumerate(M.COMPONENTS):
            for k, r in enumerate(with_steps):
                e = r["curves"][name, "error"]
                if e is not None:
                    ax[c].plot(e, np.linspace(0, 100, 201), color=color(k), label=r["id"])
            ax[c].set(title=NAMES[name], xlabel=f"absolute error [{UNITS[name]}]", ylim=(0, 100))
            ax[c].set_xlim(left=0)
        ax[0].set_ylabel("% of commanded time")
        legend_above(fig, ax[0], 8)
        figs["errors"] = save(fig, folder, "error_distribution")

    with_runs = [r for r in results if r.get("runs")]
    if with_runs:
        fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 3.9))
        for a, (key, label, unit) in zip(ax.flat, (("roll_std_deg", "Roll, std", "deg"), ("pitch_std_deg", "Pitch, std", "deg"),
                                                   ("gyro_rollpitch_mean_filt", "Roll-pitch rate, mean", "rad/s"),
                                                   ("acc_vertical_rms", "Vertical acceleration, RMS", "m/s²"), ("jerk_rms", "Jerk, RMS", "m/s³"),
                                                   ("pitch_p95_abs_deg", "|Pitch|, 95th percentile", "deg"))):
            boxes(a, [[q[key] for q in r["runs"] if key in q] for r in with_runs], [r["id"] for r in with_runs], unit, label)
        figs["stability"] = save(fig, folder, "stability_boxplots")

    if n > 1:
        v = np.array([[dig(r["metrics"], k) for r in results] for k, _, _ in KEY])
        with np.errstate(all="ignore"):
            rel = 100 * (v / np.nanmean(v, axis=1, keepdims=True) - 1)
        lim = max(10.0, np.nanmax(np.abs(rel)))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [BLUE, "#f0f0f0", ORANGE])
        fig, ax = plt.subplots(figsize=(min(WIDTH, 3.6 + 0.6 * n), 3.6))
        im = ax.imshow(rel, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(rel.shape[0]):
            for j in range(n):
                if np.isfinite(v[i, j]):
                    ax.text(j, i, f"{v[i, j]:.3g}", ha="center", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(n), ids)
        ax.set_yticks(range(len(KEY)), [f"{l} [{u}]" for _, l, u in KEY])
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="difference from the mean of the recordings [%]")
        figs["heatmap"] = save(fig, folder, "heatmap")
    return figs
