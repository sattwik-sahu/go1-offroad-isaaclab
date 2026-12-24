# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause
"""Writes test/data/camera_torque: a made-up policy that shares nothing with the walking policy.

Two networks, a depth image, foot forces, an unusual command, memory, torque output, other joint names. The sums are
simple, so the test can check every connection. Needs the Python package `onnx`:  python3 test/make_test_policy.py
"""

from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as h

out = Path(__file__).parent / "data" / "camera_torque"
out.mkdir(parents=True, exist_ok=True)
FLOAT, INT = T.FLOAT, T.INT64
joints = [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf")]


def info(name, shape, kind=FLOAT):
    return h.make_tensor_value_info(name, kind, shape)


def save(name, nodes, inputs, outputs, constants=()):
    graph = h.make_graph(nodes, name, inputs, outputs, list(constants))
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, out / f"{name}.onnx")


# latent = mean(depth)
save(
    "encoder",
    [h.make_node("ReduceMean", ["depth", "axes"], ["mean"], keepdims=0), h.make_node("Reshape", ["mean", "s"], ["latent"])],
    [info("depth", [1, 1, 2, 3])],
    [info("latent", [1, 1])],
    [h.make_tensor("axes", INT, [4], [0, 1, 2, 3]), h.make_tensor("s", INT, [2], [1, 1])],
)
# torque = latent + body_height + steps - 0.1 * joint_vel;  feet_sum = sum(feet)
save(
    "actor",
    [
        h.make_node("Mul", ["joint_vel", "tenth"], ["damping"]),
        h.make_node("Cast", ["steps_in"], ["steps_f"], to=FLOAT),
        h.make_node("Add", ["latent_in", "body_height"], ["a"]),
        h.make_node("Add", ["a", "steps_f"], ["b"]),
        h.make_node("Sub", ["b", "damping"], ["torque"]),
        h.make_node("ReduceSum", ["feet", "axis"], ["feet_sum"], keepdims=1),
        h.make_node("Add", ["steps_in", "one"], ["steps_out"]),
    ],
    [info("latent_in", [1, 1]), info("body_height", [1, 1]), info("joint_vel", [1, 12]), info("feet", [1, 4]),
     info("steps_in", [1], INT)],
    [info("torque", [1, 12]), info("feet_sum", [1, 1]), info("steps_out", [1], INT)],
    [h.make_tensor("tenth", FLOAT, [], [0.1]), h.make_tensor("one", INT, [1], [1]), h.make_tensor("axis", INT, [1], [1])],
)
names = ", ".join(joints)
(out / "camera_torque.yaml").write_text(f"""models:
  actor:
    inputs:
    - {{name: latent_in, dtype: float32, shape: [1, 1]}}
    - {{name: body_height, dtype: float32, shape: [1, 1]}}
    - {{name: joint_vel, dtype: float32, shape: [1, 12], kind: state/joint/velocity, element_names: [[{names}]]}}
    - {{name: feet, dtype: float32, shape: [1, 4]}}
    - {{name: steps_in, dtype: int64, shape: [1]}}
    outputs:
    - {{name: torque, dtype: float32, shape: [1, 12], kind: target/joint/effort, element_names: [[{names}]]}}
    - {{name: feet_sum, dtype: float32, shape: [1, 1]}}
    - {{name: steps_out, dtype: int64, shape: [1]}}
    parameters: {{model_path: actor.onnx, backend: onnx}}
  encoder:
    inputs:
    - {{name: depth, dtype: float32, shape: [1, 1, 2, 3], kind: state/camera/depth}}
    outputs:
    - {{name: latent, dtype: float32, shape: [1, 1]}}
    parameters: {{model_path: encoder.onnx, backend: onnx}}
pipeline:
  configs: {{frequency: 100.0}}
  data_flow: {{encoder/latent: [actor/latent_in]}}
  feedback_flow: {{actor/steps_out: [actor/steps_in]}}
  inputs: {{encoder: [depth], actor: [body_height, joint_vel, feet]}}
  outputs: {{actor: [torque, feet_sum]}}
""")
joint_names = "\n".join(f"  {j}: {j}_joint" for j in joints)
(out / "deploy.yaml").write_text(f"""inputs:
  depth:
    topic: /camera/depth
    image: {{resize: [2, 3]}}
    max: 2000                 # millimetres
    scale: 0.001              # to metres
    timeout: 0.5
    on_timeout: damp
  body_height:
    topic: height
    type: geometry_msgs/msg/PoseStamped
    fields: [pose.position.z]
    default: 0.3
    timeout: 0.5
  feet:
    interfaces: [FL_foot/force.z, FR_foot/force.z, RL_foot/force.z, RR_foot/force.z]
outputs:
  torque: {{limit: 15}}
  feet_sum: {{topic: feet_sum}}
gains: {{kd: 0.2}}
joint_names:
{joint_names}
""")
