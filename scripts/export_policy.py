# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained policy as a LEAPP bundle (ONNX + description) and check it.

    python scripts/export_policy.py                       newest checkpoint
    python scripts/export_policy.py <run folder or .pt>   a particular one

The bundle lands in ``<run>/leapp/``. It contains the observation scaling, the 10-step history, the network, the action
scaling and the motor gains, so the robot only has to supply raw sensor values. LEAPP replays recorded samples through
the ONNX file and fails if the result differs from PyTorch.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from isaaclab.utils.leapp import export_annotator

from isaaclab_rl.entrypoints.backends import export_rsl_rl

from omegaconf import OmegaConf

import go1_offroad.tasks  # noqa: F401  registers the task
from go1_offroad.assets.go1 import GO1_CFG, JOINT_NAMES
from go1_offroad.learning.config import PROJECT_DIR, find_checkpoint, to_overrides

TASK = "Go1Offroad-Locomotion-GO1"


def newton_motor_gains(asset):
    """Read kp and kd from the motors.

    Replaces an Isaac Lab 3.0.0 function that overlooks motors simulated inside Newton and exports zero gains for
    them. Zero gains would leave the real robot limp, so :func:`check_bundle` also verifies the numbers.
    """
    # Imported late on purpose: loading the MDP code before the exporter has switched off TorchScript would freeze
    # parts of the observation into constants.
    from go1_offroad.tasks.locomotion.mdp.observations import read_gains

    kp, kd = asset.data.default_joint_stiffness.torch.clone(), asset.data.default_joint_damping.torch.clone()
    joints = asset.actuators._group_joint_indices["legs"]
    kp[:, joints], kd[:, joints] = read_gains(asset)
    return kp, kd


def use_float_counters(folder: Path) -> None:
    """Make every input and output float32, the only type NVIDIA Isaac ROS Deploy 5.1 passes to a policy.

    Isaac Lab's history keeps an int64 counter per observation ("how many steps are stored"). The counter keeps its value,
    only the type at the border of the file changes: it is converted right after it enters and before it leaves.
    """
    import onnx
    from onnx import TensorProto, helper
    from safetensors.numpy import load_file, save_file

    model_path, yaml_path = folder / f"{TASK}.onnx", folder / f"{TASK}.yaml"
    model = onnx.load(model_path)
    graph, before, after = model.graph, [], []
    for ports, is_input in ((graph.input, True), (graph.output, False)):
        for port in ports:
            if port.type.tensor_type.elem_type != TensorProto.INT64:
                continue
            port.type.tensor_type.elem_type = TensorProto.FLOAT
            inner = f"{port.name}_int64"
            for node in graph.node:
                for names in (node.input, node.output):
                    for i, name in enumerate(names):
                        if name == port.name:
                            names[i] = inner
            if is_input:
                before.append(helper.make_node("Cast", [port.name], [inner], to=TensorProto.INT64))
            else:
                after.append(helper.make_node("Cast", [inner], [port.name], to=TensorProto.FLOAT))
    nodes = [*before, *graph.node, *after]
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, model_path)

    values_path = folder / f"{TASK}_initial_values.safetensors"
    save_file({k: v.astype(np.float32) for k, v in load_file(values_path).items()}, values_path)

    text, data = yaml_path.read_text(), model_path.read_bytes()
    parameters = yaml.safe_load(text)["models"][TASK]["parameters"]
    text = text.replace("dtype: int64", "dtype: float32")
    text = text.replace(parameters["md5sum"], hashlib.md5(data).hexdigest())
    yaml_path.write_text(text.replace(parameters["sha256sum"], hashlib.sha256(data).hexdigest()))


def check_bundle(folder: Path) -> None:
    """Make sure the bundle is complete and carries the gains the policy was trained with."""
    import onnxruntime
    from safetensors.numpy import load_file

    description = yaml.safe_load((folder / f"{TASK}.yaml").read_text())
    model = description["models"][TASK]
    outputs = {o["name"]: o for o in model["outputs"]}
    assert outputs["joint_pos"]["element_names"][0] == JOINT_NAMES, "joint order changed"
    assert description["pipeline"]["configs"]["frequency"] == 50.0

    session = onnxruntime.InferenceSession(folder / f"{TASK}.onnx", providers=["CPUExecutionProvider"])
    feeds = {k.split("/")[-1]: v for k, v in load_file(folder / f"{TASK}_initial_values.safetensors").items()}
    for node in session.get_inputs():  # sensor inputs have no stored start value
        if node.name not in feeds:
            feeds[node.name] = np.zeros(node.shape, dtype=np.float32)
            if node.name == "robot_root_quat_w":
                feeds[node.name][..., 3] = 1.0
    assert all(p.type == "tensor(float)" for p in [*session.get_inputs(), *session.get_outputs()]), "not all float32"
    names = [o.name for o in session.get_outputs()]
    result = dict(zip(names, session.run(None, {i.name: feeds[i.name] for i in session.get_inputs()}), strict=True))
    motor = GO1_CFG.actuators["legs"]
    assert abs(result["joint_pos_kp_gains"] - motor.stiffness).max() < 1e-3, result["joint_pos_kp_gains"]
    assert abs(result["joint_pos_kd_gains"] - motor.damping).max() < 1e-3, result["joint_pos_kd_gains"]
    print(f"[export] kp {motor.stiffness}, kd {motor.damping}, joint order and ONNX Runtime: OK")


def write_reference(folder: Path, steps: int = 200) -> None:
    """Save made-up sensor readings with the policy's answers, so the robot controller can be tested against them."""
    import onnxruntime
    from safetensors.numpy import load_file

    description = yaml.safe_load((folder / f"{TASK}.yaml").read_text())
    session = onnxruntime.InferenceSession(folder / f"{TASK}.onnx", providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    state = {k.split("/")[-1]: v for k, v in load_file(folder / f"{TASK}_initial_values.safetensors").items()}
    feedback = {
        source.split("/")[-1]: target.split("/")[-1]
        for source, targets in description["pipeline"]["feedback_flow"].items()
        for target in targets
    }
    joints = next(i for i in description["models"][TASK]["inputs"] if i["name"] == "robot_joint_pos")
    standing = np.array([{"hip": 0.0, "thigh": 0.9, "calf": -1.8}[n.split("_")[1]] for n in joints["element_names"][0]])
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(steps):
        quat = np.array([0.0, 0.0, 0.0, 1.0]) + rng.normal(0, 0.05, 4)
        sensors = {
            "robot_root_ang_vel_b": rng.normal(0, 0.3, 3),
            "robot_root_quat_w": quat / np.linalg.norm(quat),
            "base_velocity": rng.uniform([-1, -0.5, -1], [1, 0.5, 1]),
            "robot_joint_pos": standing + rng.normal(0, 0.1, 12),
            "robot_joint_vel": rng.normal(0, 1.0, 12),
        }
        sensors = {k: v.astype(np.float32)[None] for k, v in sensors.items()}
        result = dict(zip(names, session.run(None, {**state, **sensors}), strict=True))
        state = {target: result[source] for source, target in feedback.items()}
        rows.append(np.concatenate([*(v[0] for v in sensors.values()), result["joint_pos"][0]]))
    np.savetxt(folder / "reference.csv", np.array(rows), delimiter=",", fmt="%.9g")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "latest"
    checkpoint = find_checkpoint(which, PROJECT_DIR / "logs/rsl_rl/go1_offroad")
    print(f"[export] {checkpoint}")
    # The task and action settings this policy was trained with.
    global TASK
    conf = OmegaConf.load(checkpoint.parent / "conf.yaml")
    TASK = conf.get("task", TASK)
    actions = to_overrides(conf.env.actions, "env.actions") if "actions" in conf.get("env", {}) else []
    argv = ["--task", TASK, "--checkpoint", str(checkpoint), *actions, *sys.argv[2:], "agent.actor.bf16=false"]
    export_annotator._effective_joint_gains = newton_motor_gains
    status = export_rsl_rl.run(argv)
    if status:
        raise SystemExit(status)
    bundle = checkpoint.parent / "leapp"
    shutil.rmtree(bundle, ignore_errors=True)
    shutil.move(checkpoint.parent / TASK, bundle)
    (bundle / "checkpoint.txt").write_text(checkpoint.name + "\n")
    use_float_counters(bundle)
    check_bundle(bundle)
    write_reference(bundle)
    print(f"[export] Bundle: {bundle.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
