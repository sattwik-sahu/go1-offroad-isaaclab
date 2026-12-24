"""Writes report.tex from the computed results. Every number and every judgement in the text is derived from the data."""

import numpy as np

import metrics as M
from plotting import KEY, dig

SYM = dict(vx="$v_x$", vy="$v_y$", wz="$\\omega_z$")
WORD = dict(vx="forward velocity", vy="lateral velocity", wz="turn rate")
UNIT = dict(vx="m/s", vy="m/s", wz="rad/s")


def esc(s):
    for a, b in (("\\", "/"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}"), ("~", " "),
                 ("^", " "), ("->", "$\\rightarrow$")):
        s = str(s).replace(a, b)
    return s


def tt(s):
    """Typewriter text that may break after a slash or an underscore."""
    s = esc(s)
    return "\\texttt{" + s[:1] + s[1:].replace("/", "/\\allowbreak{}").replace("\\_", "\\_\\allowbreak{}") + "}"


def f(x, d=3):
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def span(values, d=2, unit=""):
    """'0.12' or '0.12 to 0.15' over the recordings."""
    v = [x for x in values if np.isfinite(x)]
    if not v:
        return "not available"
    a, b = f(min(v), d), f(max(v), d)
    return (a if a == b else f"{a} to {b}") + (f"~{unit}" if unit else "")


def table(head, rows, caption, label, align=None, note="", group=""):
    align = align or "l" + "r" * (len(head) - 1)
    h = (group + "\n" if group else "") + " & ".join(f"{x}" for x in head)
    body = "\n".join(r if isinstance(r, str) else " & ".join(str(x) for x in r) + " \\\\" for r in rows)
    note = f"\n\\par\\smallskip{{\\footnotesize {note}}}" if note else ""
    if len(rows) > 32:
        return (f"\\begin{{small}}\\begin{{longtable}}{{{align}}}\\caption{{{caption}}}\\label{{{label}}}\\\\\\toprule\n{h} \\\\\\midrule\\endfirsthead\n"
                f"\\toprule {h} \\\\\\midrule\\endhead\n\\bottomrule\\endfoot\n{body}\n\\end{{longtable}}\\end{{small}}{note}\n")
    return (f"\\begin{{table}}[htbp]\\centering\\small\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{adjustbox}}{{max width=\\textwidth}}"
            f"\\begin{{tabular}}{{{align}}}\\toprule\n{h} \\\\\\midrule\n{body}\n\\bottomrule\\end{{tabular}}\\end{{adjustbox}}{note}\\end{{table}}\n")


def figure(path, out, caption, label):
    if path is None:
        return ""
    paths = path if isinstance(path, list) else [path]
    text = ""
    for k, p in enumerate(paths):
        part = f" (part {k + 1} of {len(paths)})" if len(paths) > 1 else ""
        lab = label if k == 0 else f"{label}-{k + 1}"
        text += (f"\\begin{{figure}}[htbp]\\centering\\includegraphics[width=\\textwidth,height=0.82\\textheight,keepaspectratio]{{\\detokenize{{{p.relative_to(out)}}}}}"
                 f"\\caption{{{caption}{part}}}\\label{{{lab}}}\\end{{figure}}\n")
    return text


def med(d, key, digits=2):
    """Median with quartiles of a transition statistic."""
    s = d.get(key, {})
    return f"{f(s.get('median', np.nan), digits)} [{f(s.get('q25', np.nan), digits)}, {f(s.get('q75', np.nan), digits)}]" if s.get("n") else "--"


def write(results, failed, flat, agg, figs, out, cfg):
    R = results
    n = len(R)
    g = lambda key: [dig(r["metrics"], key) for r in R]
    has = lambda key: any(np.isfinite(g(key)))
    steps = [r for r in R if r.get("transitions")]
    fs = R[0].get("fs", np.nan)
    recs = "recording" if n == 1 else "recordings"
    total = sum(r["quality"]["duration_s"] for r in R)
    est = any("estimated" in r.get("source", ["", ""])[0] for r in R)
    odo = any("odometry" in r.get("source", ["", ""])[0] for r in R)
    kind_of = lambda r: "estimated" if "estimated" in r["source"][0] else "measured by odometry" if "odometry" in r["source"][0] else "not available"
    lin_word = " or ".join(sorted({kind_of(r) for r in steps}))
    n_tr = sum(len(r["transitions"]) for r in steps)
    used = lambda c: sum(dig(r["metrics"], f"transitions.{c}.n_used") for r in steps)
    falls = sum(int(np.nan_to_num(x)) for x in g("reliability.n_falls"))
    froze = [r["id"] for r in R if r["quality"]["froze"]]
    walk = float(np.nansum(g("time.walking_s")))
    sens = {}
    for c in ("vx", "vy"):
        sens[c] = [v[c] for r in R for v in r["metrics"].get("estimate", {}).get("sensitivity", {}).values() if np.isfinite(v[c])]
    P = []
    w = P.append
    L = "\n\n"

    w(r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,microtype,amsmath,amssymb,booktabs,longtable,graphicx,adjustbox,placeins}
\usepackage[margin=2.3cm]{geometry}\usepackage[font=small,labelfont=bf]{caption}\usepackage{enumitem}\setlist{itemsep=2pt,topsep=3pt}
\usepackage[hidelinks]{hyperref}\usepackage{cleveref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\emergencystretch=2em
\renewcommand{\topfraction}{0.9}\renewcommand{\textfraction}{0.07}\renewcommand{\floatpagefraction}{0.75}
\hypersetup{pdftitle={Real-World Evaluation of an Isaac Lab Locomotion Policy on the Unitree Go1}}
\begin{document}
\begin{titlepage}\centering\vspace*{4.5cm}
{\LARGE\bfseries Real-World Evaluation of an Isaac Lab\\[4pt] Locomotion Policy on the Unitree Go1\par}\vspace{1.2cm}
{\large Experimental report, generated from ROS~2 recordings\par}\vspace{1.6cm}
""")
    first, last = min(r["quality"]["start"] for r in R), max(r["quality"]["start"] for r in R)
    w(f"{n} {recs}, {total:.0f}~s in total\\\\[3pt] recorded " + (first[:10] if first[:10] == last[:10] else f"{first[:10]} to {last[:10]}") + " (UTC)\\par\\vspace{1.2cm}")
    w("\\begin{tabular}{ll}\\toprule ID & Recording\\\\\\midrule " + " ".join(f"{r['id']} & {tt(r['name'])}\\\\" for r in R[:25]) +
      (f" & and {n - 25} more\\\\" if n > 25 else "") + "\\bottomrule\\end{tabular}\\end{titlepage}")

    # ---------------------------------------------------------------- abstract
    w("\\begin{abstract}\\noindent")
    w(f"A locomotion policy trained in Isaac Lab was run on a real Unitree Go1 and commanded by an operator. This report evaluates {n} {recs} "
      f"({total:.0f}~s, of which {walk:.0f}~s walking, {n_tr} changes of a velocity component). ")
    if has("tracking.wz.active.mae"):
        w(f"The turn rate is measured directly by the gyroscope: while a turn was commanded, the mean absolute error was {span(g('tracking.wz.active.mae'), 2, 'rad/s')}"
          + (f", and in steady turning the robot reached {span([100 + x for x in g('steady.wz.error_pct')], 0)}\\% of the commanded rate" if has("steady.wz.error_pct") else "")
          + (f". Half of a commanded change of turn rate was reached after {span([1e3 * x for x in g('transitions.wz.t50.median')], 0, 'ms')} (median per recording). " if has("transitions.wz.t50.median") else ". "))
    if est:
        w(("\\textbf{Only some recordings contain a measured linear velocity (odometry).} For the others, forward" if odo else "\\textbf{No topic contains the measured linear velocity of the robot.} Forward") +
          " and lateral velocity were therefore estimated from leg kinematics and the accelerometer. "
          "These figures are estimates and no proof of tracking accuracy" +
          (f"; they suggest a mean absolute error of {span(g('tracking.vx.active.mae'), 2, 'm/s')} forwards and {span(g('tracking.vy.active.mae'), 2, 'm/s')} sideways. " if has("tracking.vx.active.mae") else ". "))
    elif not odo:
        w("\\textbf{No topic contains the measured linear velocity of the robot, and it could not be estimated}, so linear velocity tracking is not evaluated. ")
    if has("reliability.max_tilt_deg"):
        w((f"No fall was recorded (largest tilt {span([np.nanmax(g('reliability.max_tilt_deg'))], 1)}$^\\circ$). " if not falls else f"The robot fell {falls} time(s). ") +
          f"While walking, roll and pitch varied by {span(g('stability.walking.roll_std_deg'), 1)}$^\\circ$ and {span(g('stability.walking.pitch_std_deg'), 1)}$^\\circ$ (standard deviation). ")
    if n < 5:
        w(f"With {n} {recs}, differences between recordings cannot be generalised.")
    w("\\end{abstract}\n{\\setlength{\\parskip}{0pt}\\small\\tableofcontents}\\clearpage")

    # ---------------------------------------------------------------- setup
    w("\\section{Experimental setup}")
    diag = next((r["quality"]["diagnostics"] for r in R if r["quality"].get("diagnostics")), {})
    w("The policy was trained with reinforcement learning in Isaac Lab and deployed on a Unitree Go1 with ROS~2 Jazzy. It runs as a \\texttt{ros2\\_control} controller "
      "(\\texttt{inference\\_controller}) whose joint targets pass through a \\texttt{safety\\_controller} to the robot's low-level interface"
      + (f"; the recorded controller manager reports an update rate of {esc(diag['update_rate'])}~Hz" if "update_rate" in diag else "") +
      ". According to the deployment configuration the policy is evaluated at every tenth cycle, i.e. at 50~Hz. Its inputs are the IMU, the joint positions and velocities and a velocity command.")
    w("\\paragraph{Meaning of the two command topics.} " + tt(cfg.VELOCITY_TOPIC) + " is the velocity requested by the operator. " + tt(cfg.POLICY_COMMAND_TOPIC) +
      " is \\emph{not} a measured velocity and not an output of the policy. In the source code of the deployment repository it is the output of a guard node "
      f"(\\texttt{{cmd\\_vel\\_guard}}) which forwards every command at once and sends zeros after {cfg.COMMAND_TIMEOUT}~s without a command. It is the policy's \\emph{{input}}. "
      "\\Cref{sec:command} confirms this with the data.")
    w("\\paragraph{Not recorded.} Ground type, slope, mounted payload and the operator's intention are not part of the recordings. File names may contain hints, but these are not verified here.")
    lin_txt = ("Linear velocity", "odometry topic where recorded" + (", otherwise legs and accelerometer" if est else ""), "robot's estimator" + (" or \\textbf{estimated}" if est else "")) if odo else ("Linear velocity", "leg kinematics, joint torques, accelerometer", "\\textbf{estimated}") if est else ("Linear velocity", "--", "\\textbf{not available}")
    w(table(["Quantity", "Source", "Status"], [
        ("Requested velocity", tt(cfg.VELOCITY_TOPIC), "directly observed"), ("Policy velocity input", tt(cfg.POLICY_COMMAND_TOPIC), "directly observed"),
        ("Turn rate, angular velocity", "IMU gyroscope", "directly observed"), ("Acceleration (specific force)", "IMU accelerometer", "directly observed"),
        ("Roll and pitch", "IMU orientation", "filtered by the robot's IMU"), ("Joint position and velocity", tt(cfg.JOINT_STATE_TOPIC), "directly observed"),
        ("Joint effort", tt(cfg.JOINT_STATE_TOPIC), "motor's own torque estimate (\\texttt{tauEst})"), lin_txt,
        ("Gravity-free acceleration, jerk", "computed from the IMU", "derived")],
        "What is measured and what is estimated.", "tab:status", "lll"))

    # ---------------------------------------------------------------- dataset
    w("\\section{Dataset}\nSensor streams carry their own time stamps (header); the command topics do not, so the time at which the recorder received them is used.")
    rows = []
    for r in R:
        q = r["quality"]
        c = lambda t: q["topics"].get(t, {}).get("count", 0)
        rate = lambda k: f(q["streams"][k]["rate_hz"], 1) if k in q["streams"] else "--"
        tf = q["topics"].get(cfg.TF_TOPIC, {}).get("rate_hz", np.nan)
        rows.append((r["id"], q["start"], f(q["duration_s"], 1), q["messages"], c(cfg.VELOCITY_TOPIC), c(cfg.POLICY_COMMAND_TOPIC), rate("imu"), rate("joint"), f(tf, 1),
                     f(q["active_s"], 1), "yes" if q["moving_commands"] else "no"))
    w(table(["ID", "Start (UTC)", "Length [s]", "Messages", "cmd\\_vel", "policy/cmd\\_vel", "IMU [Hz]", "Joints [Hz]", "tf [Hz]", "Active [s]", "Commands"], rows,
            "Recordings. ``Active'' is the time the inference controller reported to be active; ``Commands'' tells whether velocity commands above the threshold exist.", "tab:data", "ll" + "r" * 9))
    rows = []
    for r in R:
        for k, name in (("imu", "IMU"), ("joint", "joints")):
            s = r["quality"]["streams"].get(k)
            if s:
                rows.append((r["id"], name, s["n"], f(s["dt_max_ms"], 1), s["n_late"], s["n_gaps"], s["n_duplicate"] + s["n_backwards"], s["n_nonfinite"],
                             f(s["missing_pct"], 3), f(s["offset_median_ms"], 2), f(s["offset_max_ms"], 1)))
    if rows:
        w(table(["ID", "Stream", "Samples", "Longest interval [ms]", "Late", f"Gaps $>${cfg.MAX_GAP * 1e3:.0f} ms", "Bad order", "Non-finite", "Missing [\\%]", "Clock offset [ms]", "max [ms]"], rows,
                "Timing quality, from header time stamps. ``Late'' counts intervals above 1.5 times the median. The clock offset is receiving time minus header time; a constant small value means both clocks agree.",
                "tab:timing", "ll" + "r" * 9))
    issues = [f"{r['id']}: {esc(i)}" for r in R for i in r["quality"]["issues"] + r["skipped"]] + [f"{tt(a)} could not be analysed and is excluded: {esc(b)}" for a, b in failed]
    w("\\paragraph{Exclusions and problems.} " + ("\\begin{itemize}" + "".join(f"\\item {i}" for i in issues) + "\\end{itemize}" if issues else "None. All selected recordings are used completely."))
    tf_dyn = sorted({x for r in R for x in r["quality"]["tf_dynamic"]})
    base = sorted({x for r in R for x in r["quality"]["base_frames"]})
    w("\\paragraph{Search for a measured base velocity.} " +
      ("Odometry topics found: " + ", ".join(tt(t) for r in R for t in r["quality"]["odometry_topics"]) + ". " if odo else "No odometry topic was recorded. ") +
      (f"{tt(cfg.TF_TOPIC)} contains a transform from a fixed frame: {', '.join(map(esc, base))}. This script does not differentiate it. " if base else
       f"{tt(cfg.TF_TOPIC)} contains {len(tf_dyn)} moving transforms, all between links of the robot (for example {esc(tf_dyn[0]) if tf_dyn else '--'}); they repeat the joint angles and say nothing about motion over the ground. ") +
      ("" if odo else "\\textbf{Accuracy of linear velocity tracking can therefore not be established from a direct measurement.}"))

    # ---------------------------------------------------------------- methodology
    w("\\section{Methodology}\\subsection{Synchronisation and missing data}")
    w(f"IMU and joint samples are placed on a common time grid ({f(fs, 0)}~Hz) by linear interpolation, using header times. If the header clock differed from the receiving clock by more than "
      f"{cfg.MAX_CLOCK_OFFSET * 1e3:.0f}~ms, receiving times would be used. Nothing is interpolated across sensor gaps longer than {cfg.MAX_GAP * 1e3:.0f}~ms; these stay empty in every later step. "
      "Duplicate, backward and non-finite samples are removed from the working copy. The recordings themselves are opened read-only. Commands are never interpolated but held until the next message.")
    w("\\subsection{Reference command}")
    w(f"The reference $r(t)$ is the last {tt(cfg.VELOCITY_TOPIC)} message. The operator's program often stops sending instead of sending zero. The guard then commands zero, so from that moment "
      "$r=0$. Without this rule the robot would be compared with commands that were no longer in force. If the policy topic is missing, the same rule is applied with the configured timeout.")
    w("\\subsection{Filtering}")
    if np.isfinite(fs):
        w(f"All low-pass filters are Butterworth filters of order {cfg.FILTER_ORDER}, run forwards and backwards (no phase shift). Three cut-off frequencies are used:\\begin{{itemize}}"
          f"\\item {cfg.FILTER_CUTOFF:.0f}~Hz for angular velocity, acceleration and jerk (effective $-3$~dB point {M.effective_cutoff(fs, cfg.FILTER_CUTOFF):.1f}~Hz)"
          + (f". The legs repeat their motion at about {span(g('stride.frequency_hz'), 1, 'Hz')}, so several harmonics of the gait pass, while the impact vibration visible above this frequency in the spectra (appendix) is removed" if has("stride.frequency_hz") else "") +
          f". The sampling rate allows frequencies up to {fs / 2:.0f}~Hz."
          f"\\item {cfg.VELOCITY_FILTER_CUTOFF:.0f}~Hz for tracking errors, settling and overshoot: the motion of the body, with the stride still visible."
          f"\\item {cfg.TRANSIENT_FILTER_CUTOFF:.0f}~Hz for response delay and rise time. A filter without phase shift looks ahead; at {cfg.VELOCITY_FILTER_CUTOFF:.0f}~Hz the robot would seem to react before the command. "
          f"A perfect step gets a rise time of {1e3 * M.filter_rise_time(fs, cfg.TRANSIENT_FILTER_CUTOFF):.0f}~ms from this filter, which is the shortest time that can be observed.\\end{{itemize}}"
          "Raw values are reported next to filtered ones.")
    if est:
        w("\\subsection{Estimated linear velocity}")
        w("This is an \\textbf{estimate, not a measurement and not ground truth}. It rests on the assumption that a loaded foot does not slip. For foot $i$ with joint angles $q_i$, contact point $p_i(q_i)$ relative "
          "to the trunk (including the rolling of the round foot) and gyroscope reading $\\omega$, the trunk velocity is")
        w("\\begin{equation} v_i = -\\left(\\dot p_i + \\omega\\times p_i\\right). \\end{equation}")
        w(f"A foot counts as loaded if its vertical force, $-J_i^{{-\\top}}\\tau_i$ from the motors' torque estimates, exceeds {cfg.FOOT_FORCE_THRESHOLD:.0f}~N. The feet give the level; "
          "the gravity-free acceleration $a$ gives the fast changes, because pushing and swinging legs look like loaded ones for moments:")
        w("\\begin{equation} \\dot v = a - \\omega\\times v + \\frac{1}{T}\\,\\frac{\\sum_i w_i (v_i - v)}{\\sum_i w_i},\\qquad w_i = \\frac{1}{1+\\lVert v_i-v\\rVert^2/s^2}\\ \\text{(loaded feet only)} \\end{equation}")
        w(f"with $T={cfg.FUSION_TIME}$~s and $s={cfg.FOOT_OUTLIER_SPEED}$~m/s. The acceleration is thus never integrated for much longer than $T$. Geometry comes from the recorded robot description. "
          "The filter runs forward in time only. How far the estimate can be trusted is examined in \\cref{sec:trust}.")
    w("\\subsection{Tracking metrics}\nWith the velocity $y_k$, reference $r_k$, error $e_k=y_k-r_k$ and sample time $\\Delta t$:")
    w(r"""\begin{align}
\mathrm{MAE}&=\tfrac1N\textstyle\sum|e_k| & \mathrm{RMSE}&=\sqrt{\tfrac1N\textstyle\sum e_k^2} & \mathrm{Bias}&=\tfrac1N\textstyle\sum e_k\\
\mathrm{NMAE}&=\mathrm{MAE}\,/\,\tfrac1N\textstyle\sum|r_k| & \mathrm{IAE}&=\textstyle\sum|e_k|\,\Delta t & \mathrm{Dir.\ bias}&=\tfrac1N\textstyle\sum \operatorname{sign}(r_k)\,e_k
\end{align}""")
    w("together with the maximum, median and 95th percentile of $|e_k|$. Commands in both directions cancel in the bias, so the directional bias is added: negative means slower than commanded. "
      f"``Commanded'' samples are those with $|r_k|\\ge{cfg.COMMAND_THRESHOLD}$ for the component in question, \\emph{{including}} all transients. NMAE is given only for these. ``Whole recording'' starts at the first command and includes standing.")
    w("\\subsection{Steady state}")
    w(f"A segment is a period in which no component of the command changes. Its first {cfg.STEADY_STATE_EXCLUDE}~s are always excluded, whether or not the robot had settled, and at least {cfg.STEADY_STATE_MIN}~s must remain. "
      "The fixed rule avoids choosing favourable intervals; a robot that has not settled by then increases the error. Within a recording, segments are weighted by duration. The error percentage is "
      "$100\\,\\operatorname{sign}(r)(\\bar y-r)/|r|$. The standard deviation is taken around the mean of each segment.")
    w("\\subsection{Transient response}")
    tol = cfg.SETTLING_TOLERANCE
    w("Every change of one component is a transition from $r_0$ to $r_1$, evaluated until the component changes again, at most "
      f"{cfg.TRANSITION_WINDOW:.0f}~s. $y_0$ is the mean velocity in the 0.1~s before. With $s(t)=(y-y_0)/(r_1-y_0)$:\\begin{{itemize}}"
      "\\item \\textbf{Response delay}: first time with $s\\ge0.1$ for at least 40~ms. \\textbf{$t_{50}$}: the same for $s\\ge0.5$. \\textbf{Rise time}: from $s=0.1$ to $s=0.9$."
      f"\\item \\textbf{{Settling time}}: start of the first period of at least {cfg.SETTLING_DWELL}~s within $\\pm{tol['vx']}$~m/s ($v_x$), $\\pm{tol['vy']}$~m/s ($v_y$) or $\\pm{tol['wz']}$~rad/s ($\\omega_z$) of $r_1$."
      "\\item \\textbf{Overshoot}: largest excursion beyond $r_1$, in percent of $|r_1-r_0|$. \\textbf{Peak error} and \\textbf{IAE} over the window; the peak is dominated by the moment of the change itself.\\end{itemize}"
      f"Transitions shorter than {cfg.TRANSITION_MIN_WINDOW}~s, and those that begin before the robot had reached half of the previous step, are counted but not evaluated. The success rate uses only transitions that lasted at least "
      f"{cfg.SETTLING_MIN_WINDOW:.0f}~s; one that does not settle is a failure and gets no settling time. Shorter ones cannot be judged, because counting their successes but not their failures would flatter the robot.")
    w("\\textbf{Reaction of the legs}: for commands given while the robot stood still, the time until the mean absolute joint velocity exceeds 0.25~rad/s.")
    w("\\subsection{Stability and smoothness}")
    w("Roll $\\phi$ and pitch $\\theta$ follow from the IMU quaternion (Z--Y--X convention; positive pitch is nose down). The mean describes a sustained inclination, the standard deviation the oscillation around it; "
      "$\\mathrm{RMS}^2=\\mathrm{mean}^2+\\mathrm{std}^2$. The accelerometer measures the specific force $f$ (9.81~m/s$^2$ upwards at rest). The gravity-free acceleration in world axes is $a=R f-(0,0,9.81)^\\top$ with the IMU orientation $R$. "
      "Jerk is $\\dot a$, by central differences of the filtered acceleration; RMS, mean and peak refer to $\\lVert\\dot a\\rVert$. Its value depends strongly on the cut-off frequency, so it is comparable only between analyses with the same filter. "
      f"``Walking'' is the time with a command, plus {cfg.WALK_MARGIN}~s after it. A fall is a roll or pitch above {cfg.FALL_ANGLE:.0f}$^\\circ$.")
    w("\\subsection{Joints and gait}")
    w("RMS values refer to walking, ranges and peaks to the whole recording. Joint acceleration (as a measure of smoothness) is the derivative of the filtered joint velocity. A discontinuity is a change of position between two samples that exceeds 1.5 times the joint's velocity limit. "
      "The stride frequency is the highest peak of the autocorrelation of the thigh velocities between 0.83 and 5~Hz, over walking periods of at least 2.4~s. Foot contact times are not reported: no contact sensor was recorded.")
    w("\\subsection{Statistics}")
    w("Every recording counts once in comparisons, whatever its length. Transitions are nested in recordings and are never pooled across them. Intervals for transition medians are 95\\% bootstrap intervals \\emph{within} one recording (from 8 observations); "
      "they describe that recording, not other days or robots. Confidence intervals across recordings need at least 5 recordings" + (f" and are not given here ({n})." if n < 5 else "."))

    # ---------------------------------------------------------------- command analysis
    w("\\section{Command chain}\\label{sec:command}")
    rows = []
    for r in R:
        c = r["metrics"]["commands"]
        rows.append((r["id"], c["n_external"], c.get("n_matched", "--"), c.get("n_modified", "--"), c.get("n_inserted_zero", "--"), f(c.get("latency_median_ms", np.nan), 2), f(c.get("latency_max_ms", np.nan), 2),
                     c.get("n_timeouts", "--"), f(c.get("timeout_median_s", np.nan), 2), c.get("n_explicit_zero", "--")))
    w(table(["ID", "cmd\\_vel", "identical in policy topic", "changed", "added zeros", "delay median [ms]", "delay max [ms]", "timeouts", "silence before zero [s]", "zeros sent by operator"], rows,
            f"Comparison of {tt(cfg.VELOCITY_TOPIC)} and {tt(cfg.POLICY_COMMAND_TOPIC)}.", "tab:commands"))
    both = [r["metrics"]["commands"] for r in R if r["metrics"]["commands"].get("n_policy") and r["metrics"]["commands"].get("n_external")]
    if both:
        same = all(c["n_modified"] == 0 and not c["n_unmatched_external"] for c in both)
        w(("Every external command appears unchanged in the policy topic. Commands are not clipped, smoothed or scaled; the only addition are zeros. " if same else
           "Some commands differ between the two topics, see \\cref{tab:commands}: commands were changed or lost on the way. ") +
          f"The largest delay is {span([max(c['latency_max_ms'] for c in both)], 2, 'ms')}" + (", negligible against the 20~ms period of the policy. " if max(c["latency_max_ms"] for c in both) < 5 else ". ") +
          f"The operator's program fell silent {sum(c['n_timeouts'] for c in both)} times, and the guard then commanded zero after about {span([c['timeout_median_s'] for c in both], 2, 's')}. " +
          ("Stops are therefore often caused by the timeout. " if sum(c["n_timeouts"] for c in both) > sum(c["n_explicit_zero"] for c in both) else ""))
    acts = [r["quality"]["active_events"] for r in R]
    if any(len([1 for _, v in a if v]) and any(not v and t < r["quality"]["duration_s"] - 1 for t, v in a) for a, r in zip(acts, R)):
        w("The inference controller was switched during at least one recording; the times are in \\texttt{processed/per\\_bag/*/quality.json}.")
    else:
        w("The inference controller was already active at the start of every recording in which it reported, and stayed active until the end or until shutdown. The effect of activation can therefore not be analysed.")

    beyond = [(r["id"], dig(r["metrics"], "time.beyond_training_s"), r["metrics"].get("command_max", {})) for r in steps]
    hit = [b for b in beyond if b[1] > 0]
    tr = cfg.TRAINED_RANGE
    w(f"\\paragraph{{Training range.}} The policy was trained with commands up to $\\pm${tr['vx']}~m/s forwards, $\\pm${tr['vy']}~m/s sideways and $\\pm${tr['wz']}~rad/s. " +
      (" ".join(f"In {i}, commands were outside this range for {f(s, 1)}~s (largest: {f(m['vx'], 2)}~m/s, {f(m['vy'], 2)}~m/s, {f(m['wz'], 2)}~rad/s)." for i, s, m in hit) +
       " These parts are included in all results; they ask for more than the policy has learned." if hit else "All commands were inside this range."))

    # ---------------------------------------------------------------- trust in estimate
    if est:
        w("\\section{How far the velocity estimate can be trusted}\\label{sec:trust}")
        E = [(r["id"], r["metrics"]["estimate"]) for r in R if "estimate" in r["metrics"]]
        w(table(["ID", "Turn rate: correlation", "slope", "RMS difference [rad/s]", "Speed while standing, RMS [m/s]", "Disagreement between feet [m/s]", "A foot loaded [\\%]"],
                [(i, f(e["correlation"], 3), f(e["slope"], 3), f(e["rmse"], 2), f(e["standing_rms"], 3), f(e["foot_disagreement"], 2), f(100 * e["coverage"], 1)) for i, e in E],
                "Checks of the leg kinematics. The first three columns compare the turn rate computed from the legs alone with the gyroscope (both below 2~Hz, while walking).", "tab:trust"))
        w(f"The legs can also predict the turn rate, which the gyroscope measures independently. The slope of {span([e['slope'] for _, e in E], 2)} shows that the leg kinematics reproduce the turn rate "
          f"{'a little too low' if np.mean([e['slope'] for _, e in E]) < 0.98 else 'about correctly'}. This checks the geometry and the contact detection, but it does not prove the same accuracy for linear velocity. "
          "Slipping feet would make the estimate wrong without any sign of it in these numbers.")
        names = list(E[0][1]["sensitivity"])
        w(table(["Setting"] + [f"{i}: {SYM[c]}" for i, _ in E[:6] for c in ("vx", "vy")],
                [[esc(k)] + [f(e["sensitivity"][k][c], 1) for _, e in E[:6] for c in ("vx", "vy")] for k in names],
                "Steady-state error in percent under other settings of the estimator. Negative: slower than commanded.", "tab:sens"))
        if sens["vx"]:
            w(f"The steady forward error ranges from {f(min(sens['vx']), 0)}\\% to {f(max(sens['vx']), 0)}\\% depending on the setting" +
              (f", the lateral one from {f(min(sens['vy']), 0)}\\% to {f(max(sens['vy']), 0)}\\%" if sens["vy"] else "") +
              ". \\textbf{Differences smaller than this range must not be interpreted}, neither between recordings nor between the robot and its command.")

    # ---------------------------------------------------------------- per recording
    w("\\section{Results per recording}")
    for r in R:
        m, i = r["metrics"], r["id"]
        w(f"\\subsection{{{i}: {tt(r['name'])}}}")
        t = []
        if "time" in m:
            t.append(f"{f(m['time']['walking_s'], 0)}~s of walking and {f(m['time']['standing_s'], 0)}~s of standing.")
        if r.get("transitions"):
            wz = m["transitions"].get("wz", {})
            t.append(f"{len(r['transitions'])} changes of a velocity component.")
            if wz.get("n_judged"):
                t.append(f"Of the turn-rate changes held for at least {cfg.SETTLING_MIN_WINDOW:.0f}~s, {wz['n_settled']} of {wz['n_judged']} settled.")
        rel = m.get("reliability")
        if rel:
            t.append(f"The largest tilt, {f(rel['max_tilt_deg'], 1)}$^\\circ$, occurred {f(rel['max_tilt_time_s'], 1)}~s after the start" +
                     (", while walking." if rel["max_tilt_walking"] else ", while \\emph{no} command was active. Whether someone touched or moved the robot cannot be seen in the data."))
        w(" ".join(t))
        if "tracking" in m:
            rows = []
            for c in M.COMPONENTS:
                if c not in m["tracking"]:
                    continue
                for lab, key in (("commanded", "active"), ("commanded, unfiltered", "active_raw"), ("whole recording", "all"), ("other axis commanded", "other_axis")):
                    e = m["tracking"][c][key]
                    if e["n"]:
                        rows.append([SYM[c] if key == "active" else "", lab, e["n"]] + [f(e.get(k, np.nan), 3) for k in ("mae", "rmse", "bias", "directional_bias", "median_abs", "p95_abs", "max_abs")] +
                                    [f(e.get("nmae_pct", np.nan), 1), f(e["iae"], 2)])
                rows.append("\\addlinespace")
            w(table(["", "Samples", "$N$", "MAE", "RMSE", "Bias", "Dir. bias", "Median", "95\\%", "Max", "NMAE [\\%]", "IAE"], rows[:-1],
                    f"{i}: tracking errors ($v_x$, $v_y$ in m/s, {kind_of(r)}; $\\omega_z$ in rad/s, measured). IAE in m or rad.", f"tab:track-{i}", "ll" + "r" * 10))
            rows = []
            for c in M.COMPONENTS:
                levels = sorted({round(q["command"], 2) for q in r["segments"] if q["component"] == c and q["active"]})
                for v in levels:
                    s = [q for q in r["segments"] if q["component"] == c and q["active"] and round(q["command"], 2) == v]
                    k = M.steady_summary(s, c, True)
                    rows.append((SYM[c], f(v, 2) + ("$^*$" if abs(v) > tr[c] * 1.02 else ""), k["n_segments"], f(k["n"] / r["fs"], 1), f(k["mae"], 3), f(k["rmse"], 3), f(k["bias"], 3), f(k["std"], 3), f(k["error_pct"], 1)))
                k = m["steady"].get(c, {})
                if k.get("n_segments"):
                    rows.append((SYM[c], "\\textbf{all}", k["n_segments"], f(k["n"] / r["fs"], 1), f(k["mae"], 3), f(k["rmse"], 3), f(k["bias"], 3), f(k["std"], 3), f(k["error_pct"], 1)))
                u = m["steady"].get(c + "_uncommanded", {})
                if u.get("n_segments"):
                    rows.append((SYM[c], "0, other axis", u["n_segments"], f(u["n"] / r["fs"], 1), f(u["mae"], 3), f(u["rmse"], 3), f(u["bias"], 3), f(u["std"], 3), "--"))
                rows.append("\\addlinespace")
            w(table(["", "Command", "Segments", "Time [s]", "MAE", "RMSE", "Bias", "Std", "Error [\\%]"], rows[:-1], f"{i}: steady state by commanded value.", f"tab:steady-{i}", "llrrrrrrr",
                    "$^*$ outside the training range." if any("$^*$" in str(q) for q in rows) else ""))
            rows = []
            for c in M.COMPONENTS:
                T = m["transitions"].get(c)
                if not T:
                    continue
                for kd, s in [("all", T)] + [x for x in T["by_kind"].items() if x[1]["n_total"]]:
                    rows.append((SYM[c] if kd == "all" else "", kd, f"{s['n_used']}/{s['n_total']}", med(s, "delay", 3), med(s, "t50", 3), med(s, "rise"), med(s, "settling"), f"{s['n_settled']}/{s['n_judged']}",
                                 med(s, "overshoot_pct", 0), f(s["peak_error"]["median"], 2), med(s, "iae")))
                rows.append("\\addlinespace")
            w(table(["", "Transition", "used", "Delay [s]", "$t_{50}$ [s]", "Rise [s]", "Settling [s]", "settled", "Overshoot [\\%]", "Peak err.", "IAE"], rows[:-1],
                    f"{i}: transient response, median [quartiles]. ``used'': evaluated of all transitions; ``settled'': of those held long enough to judge.", f"tab:trans-{i}", "ll" + "r" * 9))
        F = r["figures"]
        w(figure(F.get("tracking"), out, f"{i}: commanded and actual velocity (linear: {kind_of(r)}; turning: measured), {cfg.VELOCITY_FILTER_CUTOFF:.0f}~Hz low-pass.", f"fig:track-{i}"))
        w(figure(F.get("steady"), out, f"{i}: steady-state velocity of every segment against its command.", f"fig:steady-{i}"))
        w(figure(F.get("steps"), out, f"{i}: representative transitions. For each component and kind, the transition with the middle $t_{{50}}$ is shown.", f"fig:steps-{i}"))
        w(figure(F.get("steps_all"), out, f"{i}: all starts (top) and stops (bottom), scaled to the step: 0 is the old command, 1 the new one. Curves end when the command changes again or fewer than 3 remain.", f"fig:stepsall-{i}"))
        w("\\FloatBarrier")

    # ---------------------------------------------------------------- combined
    w("\\section{Combined results}\\subsection{Velocity tracking}")
    if steps:
        rows = []
        for c in M.COMPONENTS:
            for r in steps:
                m = r["metrics"]
                if c in m["tracking"] and m["tracking"][c]["active"]["n"]:
                    a, s, T = m["tracking"][c]["active"], m["steady"][c], m["transitions"][c]
                    ci = T["t50"]["ci"]
                    rows.append((SYM[c], r["id"], f(a["n"] / r["fs"], 1), f(a["mae"], 3), f(a["rmse"], 3), f(a["nmae_pct"], 1), s.get("n_segments", 0), f(s.get("error_pct", np.nan), 1), T["n_used"], f(T["delay"]["median"], 3),
                                 f(T["t50"]["median"], 3) + (f" ({f(ci[0], 3)}--{f(ci[1], 3)})" if np.isfinite(ci[0]) else ""), f(T["settling"]["median"], 2), f"{T['n_settled']}/{T['n_judged']}"))
            rows.append("\\addlinespace")
        w(table(["", "ID", "Time [s]", "MAE", "RMSE", "NMAE [\\%]", "steady segm.", "steady err. [\\%]", "transitions", "Delay [s]", "$t_{50}$ [s] (95\\% CI)", "Settling [s]", "settled"], rows[:-1],
                f"Tracking in all recordings. $v_x$, $v_y$ are {lin_word}, $\\omega_z$ is measured by the gyroscope.", "tab:combined", "ll" + "r" * 11))
        w(figure(figs.get("response"), out, "Scaled step responses of all recordings: median and middle half of the transitions within each recording.", "fig:response"))
        w(figure(figs.get("errors"), out, "Share of the commanded time with an absolute error below a given value.", "fig:errors"))
        w(figure(figs.get("transients"), out, "Transient response per recording. Dots are single transitions, boxes the middle half, whiskers the full range.", "fig:transients"))
    else:
        w("No recording contains velocity commands.")
    w("\\FloatBarrier\\subsection{Stability and smoothness} Attitude, angular velocity, acceleration and jerk, each while walking and while standing.")
    rows = []
    for r in R:
        for part in ("walking", "standing"):
            s = r["metrics"].get("stability", {}).get(part, {})
            if s.get("n", 0) > 1:
                rows.append((r["id"], part) + tuple(f(s[f"{a}_{b}_deg"], 2) for a in ("roll", "pitch") for b in ("mean", "rms", "std", "p95_abs", "max_abs")))
    if rows:
        w(table(["ID", "", "mean", "RMS", "std", "95\\%", "max", "mean", "RMS", "std", "95\\%", "max"],
                rows,
                "Body attitude. 95\\% and max refer to the absolute value.", "tab:attitude", "ll" + "r" * 10, group="\\multicolumn{2}{l}{} & \\multicolumn{5}{c}{Roll [deg]} & \\multicolumn{5}{c}{Pitch [deg]}\\\\\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}"))
        rows = []
        for r in R:
            for part in ("walking", "standing"):
                s = r["metrics"].get("stability", {}).get(part, {})
                if s.get("n", 0) > 1:
                    for tag, lab in (("raw", "raw"), ("filt", f"{cfg.FILTER_CUTOFF:.0f} Hz")):
                        rows.append((r["id"] if tag == "raw" else "", part if tag == "raw" else "", lab) + tuple(f(s[f"gyro_rms_{a}_{tag}"], 3) for a in "xyz") + (f(s[f"gyro_rollpitch_mean_{tag}"], 3), f(s[f"gyro_norm_p95_{tag}"], 3)))
        w(table(["ID", "", "Signal", "RMS $x$", "RMS $y$", "RMS $z$", "mean roll-pitch", "95\\% magnitude"], rows, "Angular velocity [rad/s]. The $z$ value contains the commanded turns.", "tab:gyro", "lllrrrrr"))
        rows = []
        for r in R:
            for part in ("walking", "standing"):
                s = r["metrics"].get("stability", {}).get(part, {})
                if s.get("n", 0) > 1:
                    rows.append((r["id"], part) + tuple(f(s[k], 2) for k in ("force_mean_x", "force_mean_y", "force_mean_z", "force_std_x", "force_std_y", "force_std_z", "acc_std_x", "acc_std_y", "acc_vertical_rms", "acc_vertical_p95")) +
                                tuple(f(s[k], 1) for k in ("jerk_rms", "jerk_mean_abs", "jerk_peak")))
        w(table(["ID", "", "mean $x$", "mean $y$", "mean $z$", "std $x$", "std $y$", "std $z$", "std $x$", "std $y$", "RMS $z$", "95\\% $|z|$", "RMS", "mean", "peak"],
                rows,
                "Acceleration and jerk. The specific force contains gravity.", "tab:acc", "ll" + "r" * 13, group="\\multicolumn{2}{l}{} & \\multicolumn{6}{c}{Specific force, raw, body axes [m/s$^2$]} & \\multicolumn{4}{c}{Without gravity, filtered, world axes [m/s$^2$]} & \\multicolumn{3}{c}{Jerk [m/s$^3$]}\\\\\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\\cmidrule(lr){13-15}"))
        cut = [(r["id"], r["metrics"]["jerk_cutoff"]) for r in R if r["metrics"].get("jerk_cutoff")]
        if cut:
            w("RMS jerk while walking for cut-off frequencies of 10, 20 and 40~Hz: " + "; ".join(f"{i}: " + ", ".join(f(v, 0) for v in c.values()) for i, c in cut[:6]) +
              "~m/s$^3$. It keeps growing with the cut-off, so a jerk value has no meaning without its filter.")
        w(figure(figs.get("stability"), out, "Stability of single walking periods of at least 1~s.", "fig:stability"))
    w("\\FloatBarrier\\subsection{Joints} Joint motion and effort, first for all joints, then per leg.")
    rows = [(r["id"],) + tuple(f(r["metrics"]["joint_totals"][k], 2) for k in ("vel_rms", "vel_peak", "acc_rms", "effort_rms", "effort_peak")) +
            (f(np.nanmax([j["vel_peak_pct"] for j in r["joints"]]), 0), f(np.nanmax([j["effort_peak_pct"] for j in r["joints"]]), 0), r["metrics"]["joint_totals"]["n_jumps"],
             f(r["metrics"].get("stride", {}).get("frequency_hz", np.nan), 2), f(r["metrics"].get("stride", {}).get("correlation", np.nan), 2)) for r in R if r.get("joints")]
    if rows:
        w(table(["ID", "Velocity RMS", "peak [rad/s]", "Acc. RMS [rad/s$^2$]", "Effort RMS", "peak [Nm, est.]", "peak vel. [\\% of limit]", "peak effort [\\% of limit]", "Jumps", "Stride [Hz]", "corr."], rows,
                "All joints together. Limits from the recorded robot description. ``corr.'' is the height of the autocorrelation peak: near 1 for a perfectly regular gait.", "tab:joints"))
        rows = []
        for r in R:
            for leg in sorted({j["leg"] for j in r.get("joints", [])}):
                J = [j for j in r["joints"] if j["leg"] == leg]
                q = lambda k: np.sqrt(np.mean([j[k] ** 2 for j in J]))
                rows.append((r["id"], leg, f(q("vel_rms"), 2), f(max(j["vel_peak"] for j in J), 1), f(q("acc_rms"), 1), f(q("effort_rms"), 2), f(max(j["effort_peak"] for j in J), 1)))
        w(table(["ID", "Leg", "Velocity RMS [rad/s]", "peak", "Acc. RMS [rad/s$^2$]", "Effort RMS [Nm, est.]", "peak"], rows, "Per leg (F/R: front/rear, L/R: left/right). Single joints are in the appendix.", "tab:legs", "llrrrrr"))
    w("\\FloatBarrier\\subsection{Operational reliability} Falls, interventions and timing problems, from the IMU, the log and the diagnostics in the recordings.")
    rows = []
    for r in R:
        q, m = r["quality"], r["metrics"]
        ex = q.get("diagnostics", {}).get("inference_controller.execution_time", "--")
        rows.append((r["id"], f(q["active_s"], 1), int(np.nan_to_num(dig(m, "reliability.n_falls"))) if "reliability" in m else "--", f(dig(m, "reliability.max_tilt_deg"), 1), "yes" if q["froze"] else "no", len(q["log_errors"]),
                     q["overrun_messages"], q["streams"].get("imu", {}).get("n_late", "--"), esc(ex)))
    w(table(["ID", "Active [s]", "Falls", "Max tilt [deg]", "Safety freeze", "Logged errors", "Overrun messages", "Late cycles", "Inference controller, execution time"], rows,
            "Reliability. ``Late cycles'' are IMU samples that arrived more than 1.5 periods after the previous one. The execution time is the controller's own statistic over all cycles, most of which do not run the policy; its maximum is the relevant figure.",
            "tab:reliability", "lrrrrrrrl"))
    errs = [f"{r['id']}: {esc(e)}" for r in R for e in r["quality"]["log_errors"][:3]]
    if errs:
        w("Logged errors: \\begin{itemize}" + "".join(f"\\item {e}" for e in errs) + "\\end{itemize}")

    w("\\FloatBarrier\\subsection{Comparison across recordings} One value per recording is used, so a long recording does not count more than a short one.")
    more = [("tracking.vx.active.rmse", "Forward error (RMSE)", "m/s"), ("tracking.vy.active.rmse", "Lateral error (RMSE)", "m/s"), ("tracking.wz.active.rmse", "Turn-rate error (RMSE)", "rad/s"),
            ("steady.vx.error_pct", "Forward, steady error", "\\%"), ("steady.vy.error_pct", "Lateral, steady error", "\\%"), ("steady.wz.error_pct", "Turn rate, steady error", "\\%"),
            ("transitions.vx.t50.median", "Forward: t50", "s"), ("transitions.vy.t50.median", "Lateral: t50", "s"), ("transitions.wz.settling.median", "Turn rate: settling", "s"), ("reaction.median_ms", "Reaction of the legs", "ms"),
            ("stability.walking.roll_max_abs_deg", "Roll, max (walking)", "deg"), ("stability.walking.pitch_max_abs_deg", "Pitch, max (walking)", "deg")]
    rows = []
    for key, lab, unit in KEY + more:
        if key in agg.index:
            a = agg.loc[key]
            row = [esc(lab) if "\\" not in lab else lab, unit.replace("²", "$^2$").replace("³", "$^3$"), int(a["n_recordings"])] + [f"{a[k]:.3g}".replace("-", "$-$", 1) if np.isfinite(a[k]) else "--" for k in ("mean", "std", "median", "q25", "q75", "min", "max")]
            rows.append(row + ([f"{a['ci95_low']:.3g} to {a['ci95_high']:.3g}" if np.isfinite(a["ci95_low"]) else "--"] if n >= 5 else []))
    w(table(["Metric", "Unit", "$n$", "Mean", "Std", "Median", "25\\%", "75\\%", "Min", "Max"] + (["95\\% CI of mean"] if n >= 5 else []), rows,
            f"Statistics over recordings ($n={n}$), one value per recording." + (" With so few recordings, standard deviation and quartiles only describe the spread of these values." if n < 5 else ""), "tab:aggregate",
            "llr" + "r" * (7 + (n >= 5))))
    w(figure(figs.get("bars"), out, "Key metrics per recording.", "fig:bars"))
    w(figure(figs.get("heatmap"), out, "Key metrics; colour shows the difference from the mean of the recordings. Orange is higher, which is not always worse.", "fig:heat"))
    w("\\FloatBarrier\\subsection{Influence of the chosen thresholds} The main results should not hinge on the thresholds in the settings. The tables repeat the evaluation with other values.")
    for r in steps[:8]:
        S = r["metrics"]["sensitivity"]
        rows = []
        for c in M.COMPONENTS:
            rows.append([SYM[c]] + [f"{f(S['steady_exclude'][k][c].get('error_pct', np.nan), 1)} ({S['steady_exclude'][k][c].get('n_segments', 0)})" for k in S["steady_exclude"]] +
                        [f"{S['tolerance'][k][c]['n_settled']}/{S['tolerance'][k][c]['n_judged']}" for k in S["tolerance"]])
        w(table([""] + [f"excl. {k} s" for k in S["steady_exclude"]] + [f"tol. $\\times${k}" for k in S["tolerance"]], rows,
                f"{r['id']}: steady error in \\% (segments) for different excluded times, and settled transitions for different tolerances.", f"tab:thresholds-{r['id']}"))
    w("\\FloatBarrier")

    # ---------------------------------------------------------------- discussion
    w("\\section{Discussion}")
    if steps:
        seg = [(c, np.sign(q["mean"]) == np.sign(q["command"])) for r in steps for q in r["segments"] if q["active"] for c in [q["component"]]]
        ok = {c: [b for a, b in seg if a == c] for c in M.COMPONENTS}
        w("\\paragraph{Does the robot follow the commands?} " +
          (f"In steady turning it moved in the commanded direction in {sum(ok['wz'])} of {len(ok['wz'])} segments. " if ok["wz"] else "") +
          (f"The measured turn rate deviated by {span([abs(x) for x in g('steady.wz.error_pct')], 0)}\\% from the command, " +
           ("always on the low side: the robot turns a little slower than asked. " if all(x < 0 for x in g("steady.wz.error_pct") if np.isfinite(x)) else "on both sides. ") if has("steady.wz.error_pct") else "") +
          (f"For linear velocity only the estimate exists. The direction agreed in {sum(ok['vx'])} of {len(ok['vx'])} forward/backward and {sum(ok['vy'])} of {len(ok['vy'])} lateral segments. " if est else "") +
          (f"The estimated lateral shortfall ({f(min(sens['vy']), 0)}\\% to {f(max(sens['vy']), 0)}\\%) is larger than the uncertainty found by varying the estimator, the forward one ({f(min(sens['vx']), 0)}\\% to {f(max(sens['vx']), 0)}\\%) "
           + ("is of the same size as that uncertainty. " if max(sens["vx"]) - min(sens["vx"]) >= 0.7 * abs(np.median(sens["vx"])) else "is clearer than that uncertainty. ") if est and sens["vy"] and sens["vx"] and max(sens["vy"]) < -5 and max(sens["vy"]) - min(sens["vy"]) < abs(np.median(sens["vy"])) else "") +
          "The overall errors are much larger than the steady ones, because the commands are steps: during every step even a perfect robot needs time, and the commands were often short.")
        few = [f"{SYM[c]} in {r['id']} ({r['metrics']['steady'][c].get('n_segments', 0)})" for r in steps for c in M.COMPONENTS if c in r["metrics"]["steady"] and r["metrics"]["steady"][c].get("n_segments", 0) < 5]
        if few:
            w("Several steady-state values rest on fewer than 5 segments: " + ", ".join(few[:12]) + ". They are indications, not reliable averages.")
        w("\\paragraph{How quickly does it respond?} " +
          (f"From standing, the legs began to move {span(g('reaction.median_ms'), 0, 'ms')} after the command (median); the policy itself runs every 20~ms. " if has("reaction.median_ms") else "") +
          (f"Half of a change in turn rate was reached after {span([1e3 * x for x in g('transitions.wz.t50.median')], 0, 'ms')}. " if has("transitions.wz.t50.median") else "") +
          (f"For the estimated forward velocity the same took {span([1e3 * x for x in g('transitions.vx.t50.median')], 0, 'ms')}. " if has("transitions.vx.t50.median") else "") +
          "Commands held for less than one second say little about settling and are listed separately.")
    if has("stability.walking.roll_std_deg"):
        pm, ps = g("stability.walking.pitch_mean_deg"), g("stability.standing.pitch_mean_deg")
        w("\\paragraph{Does the body oscillate?} "
          f"While walking, roll and pitch varied by {span(g('stability.walking.roll_std_deg'), 1)}$^\\circ$ and {span(g('stability.walking.pitch_std_deg'), 1)}$^\\circ$ (standard deviation) and never exceeded "
          f"{f(max(np.nanmax(g('stability.walking.roll_max_abs_deg')), np.nanmax(g('stability.walking.pitch_max_abs_deg'))), 1)}$^\\circ$. "
          f"The body was inclined by {span(pm, 1)}$^\\circ$ in pitch on average while walking and {span(ps, 1)}$^\\circ$ while standing" +
          (" (nose up). Since it is nearly the same at rest, it is a property of the posture, the IMU mounting or the ground, not an effect of walking. " if np.nanmax(np.abs(np.array(pm) - np.array(ps))) < 1 and np.nanmean(pm) < 0 else ". "))
        w("\\paragraph{Is the motion smooth?} "
          f"The vertical acceleration was {span(g('stability.walking.acc_vertical_rms'), 1)}~m/s$^2$ RMS and the jerk {span(g('stability.walking.jerk_rms'), 0)}~m/s$^3$ RMS below {cfg.FILTER_CUTOFF:.0f}~Hz. "
          "There is no general limit for these values, and no other controller was recorded for comparison. They are meant for comparing recordings made with the same method." +
          (f" No joint position jumped. Peak joint velocities reached {span([np.nanmax([j['vel_peak_pct'] for j in r['joints']]) for r in R if r.get('joints')], 0)}\\% and peak efforts {span([np.nanmax([j['effort_peak_pct'] for j in r['joints']]) for r in R if r.get('joints')], 0)}\\% of the limits." if any(r.get("joints") for r in R) and not any(dig(r["metrics"], "joint_totals.n_jumps") > 0 for r in R) else ""))
        odd = [r for r in R if "reliability" in r["metrics"] and not r["metrics"]["reliability"]["max_tilt_walking"]]
        w("\\paragraph{Signs of instability?} " + (f"The robot fell {falls} time(s). " if falls else "No fall was recorded. ") + (f"The safety controller froze the robot in {', '.join(froze)}. " if froze else "No intervention of the safety controller was found. ") +
          " ".join(f"In {r['id']} the largest tilt ({f(r['metrics']['reliability']['max_tilt_deg'], 1)}$^\\circ$ at {f(r['metrics']['reliability']['max_tilt_time_s'], 0)}~s) happened without a command; the video or the operator's memory should explain it." for r in odd[:5]))
    w("\\paragraph{Does this show a successful transfer from simulation?} " +
      (f"The data support a limited statement: a policy trained in simulation kept the robot upright for {walk:.0f}~s of walking and made it react to commands in the right direction. " if not falls and steps and has("reliability.max_tilt_deg") else "") +
      "They do not show \\emph{how much} is lost in the transfer: that needs the same commands in simulation, an independent velocity measurement and known ground. "
      "The recordings were not controlled experiments: commands, speeds, and possibly policy, payload and ground differ between them, so a difference between recordings must not be attributed to one of these causes.")

    # ---------------------------------------------------------------- limitations
    w("\\section{Limitations}\\begin{itemize}")
    if est:
        w("\\item \\textbf{No measured linear velocity" + (" in some recordings" if odo else "") + ".} The estimate assumes feet that do not slip. On slippery or soft ground it is wrong, and the recordings cannot reveal this. A motion-capture system, visual or lidar odometry would solve it.")
        w("\\item \\textbf{Joint effort is the motor's estimate.} It decides which feet count as loaded. Inertia of swinging legs is not compensated.")
    w("\\item \\textbf{The turn rate is measured in the body frame}; with the small tilt observed here the difference to the vertical axis is negligible. The gyroscope's offset was not calibrated separately.")
    w("\\item \\textbf{The attitude is the IMU's own estimate.} Accelerations can disturb it for moments. The IMU does not sit in the centre of the body, so rotations add to its acceleration.")
    w("\\item \\textbf{Command times} are receiving times at the recorder. Delays before that (keyboard, network) are unknown.")
    if steps:
        w(f"\\item \\textbf{{Operator commands}} lasted {span(g('commands.held_median_s'), 1, 's')} (median per recording), with {span(g('commands.n_levels'), 0)} different velocity commands per recording. Everything outside these commands is not covered.")
    topics = {t for r in R for t, v in r["quality"]["topics"].items() if v["count"]}
    targets = any("joint_command" in t and "transition" not in t for t in topics)
    w("\\item \\textbf{The policy's joint targets " + ("were recorded but are not evaluated here}" if targets else "were not recorded}") + ", so errors of the policy and errors of the motors cannot be separated.")
    w(f"\\item \\textbf{{Sample size.}} {n} {recs}." + (" Statements about differences between policies or conditions are not possible." if n < 5 else ""))
    w("\\end{itemize}\\paragraph{Metrics that could not be computed.}\\begin{itemize}")
    missing = []
    if est or not odo:
        missing.append("\\textbf{Measured linear velocity tracking}: no odometry or motion capture" + (" (an estimate is given instead)" if est else ""))
    missing += ["\\textbf{Response to controller activation}: the controller was active from the first message on" if not any(any(not v for _, v in a[:1]) for a in acts) else "",
                "\\textbf{Foot contact timing, duty factor, slip}: no foot force topic", "\\textbf{Joint target tracking}: joint targets " + ("recorded, but not evaluated by this script" if targets else "not recorded"),
                "\\textbf{Energy per distance}: robot mass with payload and distance not measured", "\\textbf{Loss from simulation to reality}: no matching simulation run"]
    for r in steps:
        none = [SYM[c] for c in M.COMPONENTS if c in r["metrics"]["steady"] and not r["metrics"]["steady"][c].get("n_segments")]
        if none:
            missing.append(f"\\textbf{{Steady state of {', '.join(none)} in {r['id']}}}: no command was held long enough")
    missing += [f"\\textbf{{{r['id']}}}: {esc(s)}" for r in R for s in r["skipped"]]
    w("".join(f"\\item {x}." for x in missing if x) + "\\end{itemize}")

    # ---------------------------------------------------------------- conclusion
    w("\\section{Conclusion}")
    w((f"In {n} {recs} with {walk:.0f}~s of walking the robot {'did not fall' if not falls else f'fell {falls} time(s)'}. " if has("reliability.max_tilt_deg") else "") +
      (f"It followed turn commands with a steady deviation of {span(g('steady.wz.error_pct'), 0)}\\% and reached half of a new turn rate within {span([1e3 * x for x in g('transitions.wz.t50.median')], 0, 'ms')}; this is based on a direct measurement. " if has("steady.wz.error_pct") else "") +
      (f"Linear velocity tracking can only be estimated. The estimate points to a robot that is slower than commanded, by {f(min(abs(x) for x in sens['vx']), 0)}--{f(max(abs(x) for x in sens['vx']), 0)}\\% forwards" +
       (f" and {f(min(abs(x) for x in sens['vy']), 0)}--{f(max(abs(x) for x in sens['vy']), 0)}\\% sideways" if sens["vy"] else "") + ". " if est and sens["vx"] and max(sens["vx"]) < 0 else "") +
      "For stronger statements, future recordings should include an independent velocity measurement, the policy's joint targets, longer constant commands, notes on ground and payload, and several repetitions of the same course per policy.")

    # ---------------------------------------------------------------- appendix
    w("\\clearpage\\appendix\\section{Supplementary figures and tables}")
    shaded = " Grey: walking."
    for r in R:
        i, F = r["id"], r["figures"]
        w(f"\\subsection{{{i}: {tt(r['name'])}}}")
        w(figure(F.get("commands"), out, f"{i}: external commands and what the policy received.", f"fig:cmd-{i}"))
        w(figure(F.get("attitude"), out, f"{i}: roll and pitch, dashed: mean.{shaded}", f"fig:att-{i}"))
        w(figure(F.get("gyro"), out, f"{i}: angular velocity, range between the 5th and 95th percentile in windows of 0.25~s.{shaded}", f"fig:gyro-{i}"))
        w(figure(F.get("acceleration"), out, f"{i}: acceleration without gravity in world axes, same presentation.{shaded}", f"fig:acc-{i}"))
        w(figure(F.get("joint_velocity"), out, f"{i}: joint velocity, RMS in windows of 0.5~s.{shaded}", f"fig:jv-{i}"))
        w(figure(F.get("joint_effort"), out, f"{i}: joint effort (motor estimate), RMS in windows of 0.5~s.{shaded}", f"fig:je-{i}"))
        w(figure(F.get("quality"), out, f"{i}: command intervals and spectra.", f"fig:q-{i}"))
        w(figure(F.get("gaps"), out, f"{i}: timing of the sensor streams at the recorder.", f"fig:gaps-{i}"))
        if r.get("joints"):
            w(table(["Joint", "min [rad]", "max [rad]", "to limit [rad]", "vel. RMS", "peak [rad/s]", "\\% lim.", "acc. RMS", "effort mean", "RMS", "peak [Nm, est.]", "\\% lim.", "jumps"],
                    [(tt(j["joint"]), f(j["pos_min"], 2), f(j["pos_max"], 2), f(j["limit_margin"], 2), f(j["vel_rms"], 2), f(j["vel_peak"], 1), f(j["vel_peak_pct"], 0), f(j["acc_rms"], 1), f(j["effort_mean"], 2), f(j["effort_rms"], 2),
                      f(j["effort_peak"], 1), f(j["effort_peak_pct"], 0), "--" if j["n_jumps"] is None else j["n_jumps"]) for j in r["joints"]],
                    f"{i}: single joints. ``to limit'' is the smallest distance to a position limit.", f"tab:joint-{i}"))
        w("\\FloatBarrier")
    w("\\section{Reproducibility}")
    w("The scripts and the settings used are in \\texttt{scripts/} (\\texttt{config\\_used.json}), all metrics in \\texttt{tables/}, intermediate results per recording in \\texttt{processed/per\\_bag/}, warnings in \\texttt{logs/analysis.log}. "
      "The analysis contains no random element except the bootstrap, which uses a fixed seed.")
    w("\\end{document}")
    (out / "report.tex").write_text(L.join(p for p in P if p))
