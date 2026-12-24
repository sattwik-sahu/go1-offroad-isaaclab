# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""PPO settings. ``conf/ppo`` overrides them; see ``docs/training_and_config.md``."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from go1_offroad.learning.symmetry import mirror_left_right


@configclass
class Bf16MLPModelCfg(RslRlMLPModelCfg):
    """MLP whose hidden layers run in bfloat16."""

    class_name: str = "go1_offroad.learning.models:Bf16MLPModel"
    bf16: bool = True


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Asymmetric actor-critic: the critic gets its own privileged observation group."""

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "go1_offroad"
    logger = "wandb"
    wandb_project = "go1_offroad"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = Bf16MLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = Bf16MLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # Mirrored copies of every sample (conf/ppo: symmetry_cfg.use_data_augmentation). learning/symmetry.py
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=False, data_augmentation_func=mirror_left_right),
    )
