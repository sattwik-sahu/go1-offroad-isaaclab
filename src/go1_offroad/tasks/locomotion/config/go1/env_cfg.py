# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Go1 off-road velocity tracking. ``conf/`` sets the values you are likely to change; see ``docs/``."""

from __future__ import annotations

import math
from typing import ClassVar

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from go1_offroad.assets.go1 import FOOT_NAMES, GO1_CFG, GO1_TAIL_CFG, JOINT_NAMES, TAIL_JOINT_NAMES
from go1_offroad.tasks.locomotion import mdp
from go1_offroad.terrains.cfg import OffroadTerrainCfg
from go1_offroad.terrains.world import build_world


def feet(sensor: bool = False) -> SceneEntityCfg:
    """The four feet, in FOOT_NAMES order, of the robot or of its contact sensor."""
    return SceneEntityCfg("contact_forces" if sensor else "robot", body_names=FOOT_NAMES, preserve_order=True)


def joints() -> SceneEntityCfg:
    """The twelve joints in the order of the real robot's driver."""
    return SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Off-road ground, the robot, and the sensors used by rewards and critic."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=OffroadTerrainCfg(),
        max_init_terrain_level=3,
        collision_group=-1,
    )
    robot: ArticulationCfg = replace(GO1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/trunk",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*", history_length=3, track_air_time=True
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class CommandsCfg:
    """What the robot is asked to do."""

    base_velocity = mdp.ArrowVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(0.5, 5.0),
        rel_standing_envs=0.1,
        backward_share=0.25,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class ActionsCfg:
    """Joint position targets: default pose + 0.25 x network output."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=JOINT_NAMES, preserve_order=True, scale=0.25, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """The actor sees only real sensors. The critic also sees the simulator's hidden state."""

    @configclass
    class PolicyCfg(ObsGroup):
        """45 numbers per step: IMU, command, joints, last action. The last ``history_length`` steps are stacked."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        # The LEAPP export replaces this term by "IMU orientation in, gravity direction out".
        gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": joints()}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": joints()}, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10

    @configclass
    class CriticCfg(ObsGroup):
        """Noise-free state plus everything the real robot cannot measure."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": joints()})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": joints()}, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.3},
            clip=(-1.0, 1.0),
        )
        foot_forces = ObsTerm(func=mdp.foot_contact_forces, params={"sensor_cfg": feet(sensor=True)})
        ground = ObsTerm(func=mdp.ground_under_feet)
        dynamics = ObsTerm(func=mdp.randomized_dynamics)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    """Randomization and resets."""

    # Once, when the simulation starts. Every robot keeps its own body for the whole run.
    trunk_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "mass_distribution_params": (-1.0, 1.0),
            "operation": "add",
        },
    )
    leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_(hip|thigh|calf|foot)"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    trunk_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    payload = EventTerm(  # must come after trunk_mass and trunk_com, which it builds on
        func=mdp.mount_payload,
        mode="startup",
        params={
            "mass": (0.0, 4.0),
            "position": {"x": (-0.10, 0.10), "y": (-0.04, 0.04), "z": (0.08, 0.16)},
            "size": (0.20, 0.12, 0.08),
        },
    )
    joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 2.0),
            "armature_distribution_params": (0.5, 1.5),
            "operation": "scale",
        },
    )
    # Every episode.
    motor_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(func=mdp.reset_on_terrain, mode="reset", params={})
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.8, 1.2), "velocity_range": (0.0, 0.0)},
    )
    delay = EventTerm(func=mdp.randomize_delay, mode="reset", params={"steps": (0, 4)})
    # During the episode.
    delay_change = EventTerm(
        func=mdp.randomize_delay, mode="interval", interval_range_s=(1.0, 4.0), params={"steps": (0, 4)}
    )
    push = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )
    ground = EventTerm(
        func=mdp.ground_contact,
        mode="interval",
        is_global_time=True,
        interval_range_s=(0.0, 0.0),
        params={"load": 64.0, "mass": 6.5, "max_damping": 800.0},
    )


@configclass
class RewardsCfg:
    """Terms and weights of Unitree's official Go2 velocity task, with a weaker stay-level penalty."""

    # task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # body motion
    base_lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-0.5)
    # joints
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-4)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    joint_pos = RewTerm(
        func=mdp.joint_position_penalty, weight=-0.7, params={"stand_still_scale": 5.0, "velocity_threshold": 0.3}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    energy = RewTerm(func=mdp.energy, weight=-2.0e-5)
    # feet
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.1,
        params={"sensor_cfg": feet(sensor=True), "command_name": "base_velocity", "threshold": 0.5},
    )
    air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty, weight=-1.0, params={"sensor_cfg": feet(sensor=True)}
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.1, params={"sensor_cfg": feet(sensor=True), "asset_cfg": feet()}
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(hip|thigh|calf)"),
            "threshold": 1.0,
        },
    )


@configclass
class TerminationsCfg:
    """When an episode ends."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    video_start = DoneTerm(func=mdp.video_start, time_out=True)
    left_map = DoneTerm(func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 2.0})
    trunk_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="trunk"), "threshold": 1.0},
    )
    tipped_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class CurriculumCfg:
    """Moves each robot between difficulty levels."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_by_tracking, params={"move_up": 0.75, "move_down": 0.5})
    ground_report = CurrTerm(func=mdp.ground_report)


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """200 Hz physics and a 50 Hz policy."""

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=300,
                nconmax=60,
                # "pyramidal" would tie ground stiffness to friction, see docs/terrain_and_ground.md
                cone="elliptic",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
            num_substeps=1,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
        ),
    )
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    video_envs: int = 0
    """Number of robots reserved for the videos. They stay on one patch. 0 switches this off."""
    video_patch: tuple[int, int] = (9, 10)
    """Terrain row (difficulty) and column of the filmed patch."""

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt

    CONTACT_PAIRS_PER_ENV: ClassVar[int] = 512
    """Buffer space per robot. Measured need is about 200 while robots tumble; the rest is margin."""

    def size_contact_buffers(self) -> None:
        """Make the shared contact buffer large enough for ``scene.num_envs`` robots."""
        collision = self.sim.physics.collision_cfg
        needed = self.CONTACT_PAIRS_PER_ENV * self.scene.num_envs
        collision.max_triangle_pairs = max(collision.max_triangle_pairs, needed)

    def validate_config(self) -> None:
        """Refuse to run with a contact buffer that would silently drop contacts."""
        pairs = self.sim.physics.collision_cfg.max_triangle_pairs
        if pairs < 220 * self.scene.num_envs:
            raise ValueError(
                f"max_triangle_pairs={pairs} is too small for {self.scene.num_envs} robots: contacts would be lost."
                " Use scripts/train.py, which sizes it, or set env.sim.physics.collision_cfg.max_triangle_pairs"
                f" to {self.CONTACT_PAIRS_PER_ENV * self.scene.num_envs}."
            )

    def enable_video(self, num_envs: int, size: tuple[int, int], eye: tuple[float, float, float]) -> None:
        """Film the first ``num_envs`` robots from ``eye``, given relative to the centre of the filmed patch."""
        terrain = self.scene.terrain.terrain_generator
        row, col = self.video_patch
        x = (row + 0.5 - terrain.num_rows / 2) * terrain.size[0]
        y = (col + 0.5 - terrain.num_cols / 2) * terrain.size[1]
        world = build_world(terrain)  # camera height is relative to the local ground
        ix, iy = (int(round((p + h) / world.spacing)) for p, h in zip((x, y), world.half_extent, strict=True))
        z = float(world.heights[ix, iy])
        self.video_envs = num_envs
        self.commands.base_velocity.debug_vis = True
        self.sim.physics.load_visual_shapes = True
        self.sim.visualizer_cfgs = NewtonGLVisualizerCfg(
            headless=True,
            window_width=size[0],
            window_height=size[1],
            eye=(x + eye[0], y + eye[1], z + eye[2]),
            lookat=(x, y, z),
            visible_env_indices=list(range(num_envs)),
            streaming_view=False,
            enable_live_plots=False,
        )

    def play_mode(self) -> None:
        """Called by Isaac Lab's play and export commands."""
        super().play_mode()
        self.events.push = None
        self.events.delay = self.events.delay_change = None
        self.scene.robot.actuators["legs"].max_delay = 0  # the real robot brings its own delay
        self.events.motor_gains = None  # the export stores kp and kd, so they must be the nominal ones


@configclass
class LocomotionC1EnvCfg(LocomotionEnvCfg):
    """Same task, but the network outputs joint accelerations; targets are integrated twice, so they are C1.

    Only the action term and two observations differ. See ``mdp/actions.py`` and ``docs/c1_actions.md``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos = mdp.JointAccelerationActionCfg(
            asset_name="robot", joint_names=JOINT_NAMES, preserve_order=True, state_name="joint_pos"
        )
        # The integrator memory is part of the state, so both networks see it. The actor gets only its current value:
        # it is exact and noise-free, so a 10-step history of it would only cost memory (216 numbers per robot).
        policy = self.observations.policy
        for term in vars(policy).values():
            if isinstance(term, ObsTerm):
                term.history_length = policy.history_length
        policy.history_length = None  # now set per term
        policy.joint_targets = ObsTerm(func=mdp.joint_targets, params={"action_name": "joint_pos"})
        self.observations.critic.joint_targets = ObsTerm(
            func=mdp.joint_targets, params={"action_name": "joint_pos", "export_state": False}
        )


@configclass
class LocomotionTailEnvCfg(LocomotionEnvCfg):
    """Same task with a 7-joint tail on the trunk (simulation study). Position targets for legs and tail.

    The tail is in the actions and in the joint observations of both networks. Touching the ground with it is
    penalised like a leg touching it, so it should balance by swinging rather than lean on the ground. The penalty
    for leaving the default pose covers only the legs, so moving the tail costs nothing but energy, torque and
    action changes. See docs/tail.md.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = replace(GO1_TAIL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        all_joints = SceneEntityCfg("robot", joint_names=JOINT_NAMES + TAIL_JOINT_NAMES, preserve_order=True)
        self.actions.joint_pos.joint_names = JOINT_NAMES + TAIL_JOINT_NAMES
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.params["asset_cfg"] = all_joints
            group.joint_vel.params["asset_cfg"] = all_joints
        self.rewards.joint_pos.params["asset_cfg"] = joints()
        self.rewards.tail_contact = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="tail_.*"), "threshold": 1.0},
        )
