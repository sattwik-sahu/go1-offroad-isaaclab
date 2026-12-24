# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go1 robot configuration.

Geometry, masses and joint limits come from Unitree's own ``go1_description`` URDF (the same numbers as
``unitree_go1_ros/go1_description``). See ``docs/robot.md``.
"""

from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg

from go1_offroad.assets import GO1_OFFROAD_ASSETS_DIR

FOOT_NAMES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
"""Foot bodies in Unitree SDK order. Used everywhere a per-foot quantity is stored."""

JOINT_NAMES = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
"""Joints in Unitree SDK order, which is also the order of the ``unitree_go1_ros`` driver."""

EFFORT_LIMIT = {".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 35.55}
VELOCITY_LIMIT = {".*_hip_joint": 30.1, ".*_thigh_joint": 30.1, ".*_calf_joint": 20.06}

@configclass
class DelayedDCMotorCfg(DCMotorCfg, DelayedPDActuatorCfg):
    """A DC motor whose commands arrive late.

    Isaac Lab has both models but no combination. Newton builds its motor from the fields of both base classes; the
    class name below only has to pass Isaac Lab's check for delayed motors.
    """

    class_type: type | str = DelayedPDActuatorCfg().class_type


GO1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(GO1_OFFROAD_ASSETS_DIR / "robots/go1/go1/go1.usda"),
        activate_contact_sensors=True,
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
        # The feet win every foot-ground contact (priority 1 against the ground's 0), so friction, stiffness and
        # damping written to a foot are exactly what the solver uses. condim 6 switches on rolling resistance.
        collision_props={"/.*_foot/sphere.*": [MujocoCollisionCfg(condim=6, priority=1)]},
        make_uninstanceable=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # tau = kp (q* - q) - kd dq, clipped by a torque-speed line. This is the law the Go1 motor boards run.
        "legs": DelayedDCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            actuator_effort_limit=EFFORT_LIMIT,
            saturation_effort=EFFORT_LIMIT,
            actuator_velocity_limit=VELOCITY_LIMIT,
            stiffness=25.0,
            damping=0.5,
            armature=0.01,
            friction=0.1,
            max_delay=4,  # [physics steps] the events `delay` and `delay_change` set the actual value
        ),
    },
)
"""Go1 with position targets, kp 25 and kd 0.5."""


TAIL_JOINT_NAMES = [
    "tail_roll_joint", "tail_pitch_joint", "tail_yaw_joint",
    "tail_pitch2_joint", "tail_yaw2_joint", "tail_pitch3_joint", "tail_yaw3_joint",
]  # fmt: skip
"""Joints of the simulated tail, from the trunk outwards. Made by tools/add_go1_tail.py."""

TAIL_BASE = "tail_(roll|pitch|yaw)_joint"
TAIL_OUTER = "tail_(pitch|yaw)[23]_joint"

GO1_TAIL_CFG = GO1_CFG.replace(
    spawn=GO1_CFG.spawn.replace(usd_path=str(GO1_OFFROAD_ASSETS_DIR / "robots/go1_tail/go1/go1.usda")),
    init_state=GO1_CFG.init_state.replace(joint_pos={**GO1_CFG.init_state.joint_pos, "tail_pitch_joint": 0.3}),
    actuators={
        **GO1_CFG.actuators,
        # Small motors: 0.6 kg at about 0.25 m needs 1.5 Nm to hold level.
        "tail": DelayedDCMotorCfg(
            joint_names_expr=["tail_.*"],
            actuator_effort_limit={TAIL_BASE: 6.0, TAIL_OUTER: 3.0},
            saturation_effort={TAIL_BASE: 6.0, TAIL_OUTER: 3.0},
            actuator_velocity_limit=20.0,
            stiffness={TAIL_BASE: 10.0, TAIL_OUTER: 5.0},
            damping={TAIL_BASE: 0.3, TAIL_OUTER: 0.15},
            armature=0.005,
            friction=0.02,
            max_delay=4,
        ),
    },
)
"""Go1 with a 7-joint tail (simulation only). Legs as in GO1_CFG; the tail rests raised by 0.3 rad."""
