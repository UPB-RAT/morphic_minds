# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Quadrotor gate-traversal environment with fuzzy reward systems.

Main methods (paper):
  FLRS (Mamdani / Sugeno)  – fuzzy approach + squeeze tracking
  FARS[+AF]                – FARS progress/align + squeeze tracking
  PBRS, DPBA               – potential-based baselines

Internal codes (ABLATION_VARIANT): P, BS, B, P_NO_SQ, P_CONST_GAIN, PBRS, DPBA.
All share 15-D pure-geometry observations and the same sparse task rewards.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import CUBOID_MARKER_CFG, VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

from .assets.drone_config import SQ_DRONE_CFG
from .flrs_configs import build_flrs_configs
from .pyTFuzzy import GeneralFuzzyTorch

# ======================================================================================
# Task configuration
# ======================================================================================

IS_SQUEEZE = True

DEFAULT_SQUEEZE_ANGLE_DEG = -45.0
DEFAULT_GATE_SIZE_CM = 60.0

# Gate opening sizes (cm) for gate_01..gate_05
GATE_ASSET_GAP_SIZES_CM = (
    60.0,
    60.0,
    35.0,
    60.0,
    40.0,
)

# DPBA hyperparameters
ADVICE_REWARD_C = 1.0
ADVICE_VF_HIDDEN = 32
ADVICE_VF_LR = 1e-4
ADVICE_VF_GAMMA = 0.95
REWARD_GAMMA = 0.99

# ======================================================================================
# Domain randomization
# ======================================================================================

RANDOMIZE_ROUTE_EACH_RESET = True
DEFAULT_ROUTE_NAME = "track_00"

RANDOMIZE_GATE_SIZES_EACH_RESET = True

ENABLE_GATE_HEIGHT_NOISE = True
GATE_HEIGHT_NOISE_M = 0.25

ENABLE_GATE_YAW_NOISE = True
GATE_YAW_NOISE_DEG = 5.0

GATE_POSITION_Y_RANDOMIZATION_M = 0.25

FACE_GATES_ALONG_PATH = True
FORCE_GATE0_YAW_ZERO = True

# ======================================================================================
# Gate geometry and traversal
# ======================================================================================

DEFAULT_GATE_HALF_WIDTH_M = DEFAULT_GATE_SIZE_CM / 200.0 - 0.01
DEFAULT_GATE_HALF_HEIGHT_M = DEFAULT_GATE_SIZE_CM / 200.0 - 0.01

GATE_OUTER_FRAME_HEIGHT_M = 0.8

GATE_CLEARANCE_MARGIN_M = 0.0
DRONE_BODY_RADIUS_PADDING_M = 0.01

# Advance target on geometric plane crossing regardless of fit
REQUIRE_FIT_FOR_GATE_PROGRESS = False

GATE_PASS_NORMAL_OFFSET_M = 0.25
GATE_PASS_OPENING_MARGIN_M = 0.03
GATE_PASS_CROSS_SLACK_M = 0.0

# Hold nav target past gate until body envelope exits
EXIT_CLEARANCE_M = float(os.environ.get("EXIT_CLEARANCE_M", "0.50"))

# ======================================================================================
# Sparse task rewards
# ======================================================================================

GATE_PASS_REWARD = 20.0
UNFIT_GATE_PASS_PENALTY = -20.0
COLLISION_REWARD = 0.0
FINAL_GOAL_REWARD_SCALE = 15.0

TIME_PENALTY_RATE = float(os.environ.get("TIME_PENALTY_RATE", "0.5"))
COLLISION_SCALES_WITH_TIME = os.environ.get("COLLISION_SCALES_WITH_TIME", "1") == "1"

# ======================================================================================
# Fuzzy reward parameters
# ======================================================================================

FUZZY_INFERENCE_MODE = os.environ.get("FUZZY_INFERENCE_MODE", "mamdani").strip().lower()
if FUZZY_INFERENCE_MODE not in ("mamdani", "sugeno"):
    raise ValueError("FUZZY_INFERENCE_MODE must be 'mamdani' or 'sugeno'")

FUZZY_APPROACH_SCALE = float(os.environ.get("FUZZY_APPROACH_SCALE", "1.2"))
FOLD_TRACK_SCALE = float(os.environ.get("FOLD_TRACK_SCALE", "0.8"))
FOLD_WIDTH_RANGE_M = float(os.environ.get("FOLD_WIDTH_RANGE_M", "0.10"))
FOLD_URGENCY_BOOST = float(os.environ.get("FOLD_URGENCY_BOOST", "1.5"))

# (reward_mode, fit_event, fuzzy_squeeze)
_VARIANTS = {
    "P": ("FLRS", True, True),
    "PBRS": ("PBRS", True, False),
    "P_NO_SQ": ("FLRS", True, False),
    "P_CONST_GAIN": ("FLRS", True, True),
    "B": ("FARS_DIRECT", True, False),
    "BS": ("FARS_DIRECT", True, True),
    "DPBA": ("DPBA", True, False),
}

_requested_variant = os.environ.get("ABLATION_VARIANT", "").upper()
_requested_mode = os.environ.get("REWARD_MODE", "").upper()

if _requested_variant:
    if _requested_variant not in _VARIANTS:
        raise ValueError("Supported variants: P, P_NO_SQ, P_CONST_GAIN, B, BS, PBRS, DPBA")
    ABLATION_VARIANT = _requested_variant
else:
    if _requested_mode not in ("", "FLRS", "FARS_DIRECT", "PBRS"):
        raise ValueError("Only REWARD_MODE=FLRS, FARS_DIRECT or PBRS is supported")
    ABLATION_VARIANT = "PBRS" if _requested_mode == "PBRS" else "B" if _requested_mode == "FARS_DIRECT" else "P"

REWARD_MODE, USE_FIT_EVENT, USE_FUZZY_SQUEEZE = _VARIANTS[ABLATION_VARIANT]
if _requested_mode and _requested_mode != REWARD_MODE:
    raise ValueError("ABLATION_VARIANT and REWARD_MODE conflict")
if REQUIRE_FIT_FOR_GATE_PROGRESS:
    raise ValueError("P/B/BS require identical geometric progression independent of fit")
if FOLD_WIDTH_RANGE_M <= 0.0:
    raise ValueError("FOLD_WIDTH_RANGE_M must be positive")
if EXIT_CLEARANCE_M <= 0.0:
    raise ValueError("EXIT_CLEARANCE_M must be positive")

GOAL_REACHED_RADIUS_M = float(os.environ.get("GOAL_REACHED_RADIUS_M", "0.30"))
if GOAL_REACHED_RADIUS_M <= 0.0:
    raise ValueError("GOAL_REACHED_RADIUS_M must be positive")

# FARS parameters
FARS_V_MAX = 4.0
FARS_VD_SCALE = float(os.environ.get("FARS_VD_SCALE", "10.0"))
FARS_ALIGN_SCALE = float(os.environ.get("FARS_ALIGN_SCALE", "1.0"))
FARS_USE_CLOSING_SPEED = os.environ.get("FARS_USE_CLOSING_SPEED", "0") == "1"
FARS_USE_DISTANCE_PBRS = os.environ.get("FARS_USE_DISTANCE_PBRS", "0") == "1"
FARS_DISTANCE_PBRS_SCALE = float(os.environ.get("FARS_DISTANCE_PBRS_SCALE", "1.0"))
PBRS_GAMMA = 0.99

PBRS_REWARD_GAMMA = float(os.environ.get("PBRS_REWARD_GAMMA", "0.99"))
if not math.isfinite(PBRS_REWARD_GAMMA) or not 0.0 < PBRS_REWARD_GAMMA <= 1.0:
    raise ValueError("PBRS_REWARD_GAMMA must be finite and in (0, 1]")

P_CONSTANT_GAIN = float(os.environ.get("P_CONSTANT_GAIN", "1.0"))
if not math.isfinite(P_CONSTANT_GAIN) or not 0.0 < P_CONSTANT_GAIN <= 1.6:
    raise ValueError("P_CONSTANT_GAIN must be finite and in (0, 1.6]")

print(
    f"[reward] mode={REWARD_MODE} variant={ABLATION_VARIANT or 'LEGACY'} "
    f"fuzzy_inference={FUZZY_INFERENCE_MODE} "
    f"fit_event={USE_FIT_EVENT} fuzzy_squeeze={USE_FUZZY_SQUEEZE} "
    f"approach_scale={FUZZY_APPROACH_SCALE} fold_track_scale={FOLD_TRACK_SCALE} "
    f"fold_width_range={FOLD_WIDTH_RANGE_M} fold_urgency_boost={FOLD_URGENCY_BOOST} "
    f"fars_vd_scale={FARS_VD_SCALE} fars_closing_speed={FARS_USE_CLOSING_SPEED} "
    f"fars_dist_pbrs={FARS_USE_DISTANCE_PBRS} "
    f"time_pen={TIME_PENALTY_RATE} obs_dim=15 exit_release=body_envelope "
    f"exit_clearance={EXIT_CLEARANCE_M}"
)

if REWARD_MODE == "PBRS":
    print(
        f"[active reward] variant=PBRS gamma={PBRS_REWARD_GAMMA} "
        "fuzzy_reward=False shared_task=True fit_event=True obs_dim=15 "
        "potential_initialization=zeros terminal_correction=False"
    )

print(
    f"[ablation] variant={ABLATION_VARIANT} "
    f"approach_gain={'constant' if ABLATION_VARIANT == 'P_CONST_GAIN' else 'unchanged'} "
    f"constant_gain={P_CONSTANT_GAIN if ABLATION_VARIANT == 'P_CONST_GAIN' else 'NA'} "
    f"fold_tracking={USE_FUZZY_SQUEEZE}"
)

def build_fars_vd_config(mode: str = "mamdani"):
    """FARS distance/speed fuzzy system (authors' rule intent)."""
    if mode == "sugeno":
        return {
            "inputs": {
                "distance": {
                    "universe": [0.0, 5.0],
                    "mfs": {
                        "very_close": ("left_trapmf", [0.25, 0.40]),
                        "close": ("trimf", [0.25, 0.4, 0.5]),
                        "middle": ("trimf", [0.4, 1.0, 1.5]),
                        "far": ("trimf", [1.0, 1.5, 2.0]),
                        "very_far": ("right_trapmf", [1.5, 3.0]),
                    },
                },
                "velocity": {
                    "universe": [0.0, 4.0],
                    "mfs": {
                        "very_slow": ("left_trapmf", [0.10, 0.30]),
                        "slow": ("trimf", [0.10, 0.3, 0.6]),
                        "normal": ("trimf", [0.3, 0.5, 1.0]),
                        "fast": ("trimf", [0.5, 1.5, 2.5]),
                        "very_fast": ("right_trapmf", [2.5, 4.0]),
                    },
                },
            },
            "output": {
                "universe": [-0.5, 0.5],
                "mfs": {"dummy": ("trimf", [-0.1, 0.0, 0.1])},
            },
            "output_values": [-0.50, -0.25, -0.10, 0.0, 0.15, 0.30, 0.50],
            "rules": [
                ("distance.very_far", "velocity.very_slow", 0),
                ("distance.very_far", "velocity.slow", 0),
                ("distance.very_far", "velocity.normal", 0),
                ("distance.very_far", "velocity.fast", 4),
                ("distance.very_far", "velocity.very_fast", 6),
                ("distance.far", "velocity.very_slow", 0),
                ("distance.far", "velocity.slow", 0),
                ("distance.far", "velocity.normal", 2),
                ("distance.far", "velocity.fast", 6),
                ("distance.far", "velocity.very_fast", 4),
                ("distance.middle", "velocity.very_slow", 0),
                ("distance.middle", "velocity.slow", 1),
                ("distance.middle", "velocity.normal", 5),
                ("distance.middle", "velocity.fast", 2),
                ("distance.middle", "velocity.very_fast", 2),
                ("distance.close", "velocity.very_slow", 5),
                ("distance.close", "velocity.slow", 6),
                ("distance.close", "velocity.normal", 1),
                ("distance.close", "velocity.fast", 0),
                ("distance.close", "velocity.very_fast", 0),
                ("distance.very_close", "velocity.very_slow", 1),
                ("distance.very_close", "velocity.slow", 1),
                ("distance.very_close", "velocity.normal", 1),
                ("distance.very_close", "velocity.fast", 5),
                ("distance.very_close", "velocity.very_fast", 6),
            ],
        }
    return {
        "inputs": {
            "distance": {
                "universe": [0.0, 5.0],
                "mfs": {
                    "very_close": ("left_trapmf", [0.25, 0.40]),
                    "close": ("trimf", [0.25, 0.4, 0.5]),
                    "middle": ("trimf", [0.4, 1.0, 1.5]),
                    "far": ("trimf", [1.0, 1.5, 2.0]),
                    "very_far": ("right_trapmf", [1.5, 3.0]),
                },
            },
            "velocity": {
                "universe": [0.0, 4.0],
                "mfs": {
                    "very_slow": ("left_trapmf", [0.10, 0.30]),
                    "slow": ("trimf", [0.10, 0.3, 0.6]),
                    "normal": ("trimf", [0.3, 0.5, 1.0]),
                    "fast": ("trimf", [0.5, 1.5, 2.5]),
                    "very_fast": ("right_trapmf", [2.5, 4.0]),
                },
            },
        },
        "output": {
            "universe": [-0.5, 0.5],
            "num_points": 251,
            "mfs": {
                "very_bad": ("left_trapmf", [-0.5, -0.35]),
                "bad": ("trimf", [-0.5, -0.35, -0.1]),
                "just_ok": ("trimf", [-0.05, -0.01, 0.0]),
                "ok": ("trimf", [-0.01, 0.0, 0.15]),
                "good": ("trimf", [0.0, 0.15, 0.3]),
                "very_good": ("trimf", [0.25, 0.3, 0.5]),
                "excellent": ("right_trapmf", [0.43, 0.5]),
            },
        },
        "rules": [
            ("distance.very_far", "velocity.very_slow", "very_bad"),
            ("distance.very_far", "velocity.slow", "very_bad"),
            ("distance.very_far", "velocity.normal", "very_bad"),
            ("distance.very_far", "velocity.fast", "good"),
            ("distance.very_far", "velocity.very_fast", "excellent"),
            ("distance.far", "velocity.very_slow", "very_bad"),
            ("distance.far", "velocity.slow", "very_bad"),
            ("distance.far", "velocity.normal", "just_ok"),
            ("distance.far", "velocity.fast", "excellent"),
            ("distance.far", "velocity.very_fast", "good"),
            ("distance.middle", "velocity.very_slow", "very_bad"),
            ("distance.middle", "velocity.slow", "bad"),
            ("distance.middle", "velocity.normal", "very_good"),
            ("distance.middle", "velocity.fast", "just_ok"),
            ("distance.middle", "velocity.very_fast", "just_ok"),
            ("distance.close", "velocity.very_slow", "very_good"),
            ("distance.close", "velocity.slow", "excellent"),
            ("distance.close", "velocity.normal", "bad"),
            ("distance.close", "velocity.fast", "very_bad"),
            ("distance.close", "velocity.very_fast", "very_bad"),
            ("distance.very_close", "velocity.very_slow", "bad"),
            ("distance.very_close", "velocity.slow", "bad"),
            ("distance.very_close", "velocity.normal", "bad"),
            ("distance.very_close", "velocity.fast", "very_good"),
            ("distance.very_close", "velocity.very_fast", "excellent"),
        ],
    }


class _AdviceValueFn(torch.nn.Module):
    """Small MLP used as the auxiliary value function Φ(s) for Dynamic PB VF advice."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ======================================================================================
# Layout + route
# ======================================================================================
FIVE_GATE_LAYOUTS = {
    # zigzag +x
    "track_00": [
        (-3.0, 0.0),
        (-0.5, 2.4),
        (2.2, -0.6),
        (4.8, -2.4),
        (7.2, 0.6),
    ],
    "track_01": [
        (-3.0, 0.0),
        (-0.5, -2.4),
        (2.2, 0.6),
        (4.8, 2.4),
        (7.2, -0.6),
    ],
    "track_02": [
        (-3.5, 0.0),
        (-1.0, 2.5),
        (1.8, -0.8),
        (4.5, -2.5),
        (7.0, 0.8),
    ],
    "track_03": [
        (-3.5, 0.0),
        (-1.0, -2.5),
        (1.8, 0.8),
        (4.5, 2.5),
        (7.0, -0.8),
    ],
    # forward then return
    "track_04": [
        (-3.0, 0.0),
        (-0.5, 2.05),
        (2.5, 1.2),
        (5.2, -1.0),
        (2.8, -2.06),
    ],
    "track_05": [
        (-3.0, 0.0),
        (-0.5, -2.5),
        (2.5, -1.2),
        (5.2, 1.0),
        (2.8, 2.6),
    ],
    # skewed loop
    "track_06": [
        (-3.0, 2.0),
        (0.5, 2.08),
        (3.5, 0.8),
        (1.5, -2.04),
        (-1.0, -2.2),
    ],
    "track_07": [
        (-3.2, 1.8),
        (0.2, 2.08),
        (3.4, 0.6),
        (1.2, -2.05),
        (-1.2, -2.0),
    ],
}

ROUTE_TEMPLATES_5G = {
    "track_00": {"layout": "track_00", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_01": {"layout": "track_01", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_02": {"layout": "track_02", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_03": {"layout": "track_03", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_04": {"layout": "track_04", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_05": {"layout": "track_05", "order": [0, 1, 2, 3, 4, 1, 0]},
    "track_06": {"layout": "track_06", "order": [0, 1, 2, 3, 4, 0, 1]},
    "track_07": {"layout": "track_07", "order": [0, 1, 2, 3, 4, 0, 1]},
}

# ======================================================================================
# Config helpers
# ======================================================================================


def _gate_usd_path(gate_idx: int) -> str:
    gate_size_cm = int(GATE_ASSET_GAP_SIZES_CM[gate_idx - 1])
    return str(Path(__file__).parent / f"assets/models/gate_{gate_size_cm}x{gate_size_cm}cm_ratgroup.usd")


def _make_gate_cfg(
    gate_idx: int,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/gate_{gate_idx:02d}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_gate_usd_path(gate_idx),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            scale=(1.0, 1.0, 1.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )


# ======================================================================================
# UI
# ======================================================================================


class QuadcopterEnvWindow(BaseEnvWindow):
    def __init__(self, env: "QuadcopterEnv", window_name: str = "IsaacLab"):
        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)


# ======================================================================================
# Environment config
# ======================================================================================


@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20
    decimation = 2

    action_space = 4 if IS_SQUEEZE else 3
    # goal_b (3) + 4 gate corners (12) = 15
    observation_space = 15
    state_space = 0

    debug_vis = True
    ui_window_class_type = QuadcopterEnvWindow

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 50.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    gate_01_cfg: RigidObjectCfg = _make_gate_cfg(1, pos=(-2.5, 0.0, 0.0))
    gate_02_cfg: RigidObjectCfg = _make_gate_cfg(2, pos=(-0.5, 2.8, 0.0))
    gate_03_cfg: RigidObjectCfg = _make_gate_cfg(3, pos=(2.0, 0.0, 0.0))
    gate_04_cfg: RigidObjectCfg = _make_gate_cfg(4, pos=(4.0, -2.8, 0.0))
    gate_05_cfg: RigidObjectCfg = _make_gate_cfg(5, pos=(6.5, 0.0, 0.0))

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=6,
        update_period=0.0,
        track_air_time=False,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=25,
        replicate_physics=True,
    )

    robot: ArticulationCfg = SQ_DRONE_CFG.replace(prim_path="/World/envs/env_.*/Robot")


# ======================================================================================
# Environment
# ======================================================================================


class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(
        self,
        cfg: QuadcopterEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)

        self.num_gates = 5
        self.num_goal = 1
        self.num_gate_entities = self.num_gates + self.num_goal
        self.num_corners = 4
        self.final_goal_idx = self.num_gates

        self.route_names = list(ROUTE_TEMPLATES_5G.keys())
        self.max_route_len = max(len(route["order"]) + 1 for route in ROUTE_TEMPLATES_5G.values())

        self.max_num_gates = self.max_route_len

        self.gate_order_per_env = torch.full(
            (self.num_envs, self.max_route_len),
            self.final_goal_idx,
            dtype=torch.long,
            device=self.device,
        )

        self.route_lengths = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self.gate_centers = torch.zeros(
            self.num_envs,
            self.num_gate_entities,
            3,
            device=self.device,
        )

        self.gate_corners = torch.zeros(
            self.num_envs,
            self.num_gate_entities,
            self.num_corners,
            3,
            device=self.device,
        )

        self.gate_sizes_cm = torch.full(
            (self.num_envs, self.num_gates),
            DEFAULT_GATE_SIZE_CM,
            device=self.device,
        )

        self.gate_half_w = torch.full(
            (self.num_envs, self.num_gates),
            DEFAULT_GATE_HALF_WIDTH_M,
            device=self.device,
        )

        self.gate_half_h = torch.full(
            (self.num_envs, self.num_gates),
            DEFAULT_GATE_HALF_HEIGHT_M,
            device=self.device,
        )

        self.route_normals_w = torch.zeros(
            self.num_envs,
            self.max_route_len,
            3,
            device=self.device,
        )

        self.route_dir_signs = torch.ones(
            self.num_envs,
            self.max_route_len,
            device=self.device,
        )

        self._progress_env_ids = torch.arange(
            self.num_envs,
            device=self.device,
        )

        self._actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(self.single_action_space),
            device=self.device,
        )

        self._raw_actions = torch.zeros_like(self._actions)

        self._vel_commands = torch.zeros(
            self.num_envs,
            6,
            device=self.device,
        )

        self.prev_action = torch.zeros(
            self.num_envs,
            self.cfg.action_space,
            device=self.device,
        )

        self._desired_pos_w = torch.zeros(
            self.num_envs,
            3,
            device=self.device,
        )

        self._active_gate_idx = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self._prev_active_gate_idx = torch.zeros_like(self._active_gate_idx)

        self._hold_gate_idx = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self._prev_agent_pos = self._robot.data.root_pos_w.clone()

        self._just_reset = torch.ones(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        approach_cfg, squeeze_cfg = build_flrs_configs(FUZZY_INFERENCE_MODE)
        self.fuzzy_approach = GeneralFuzzyTorch(
            approach_cfg,
            mode=FUZZY_INFERENCE_MODE,
            device=self.device,
            default_output=0.0,
        )
        self.fuzzy_squeeze = GeneralFuzzyTorch(
            squeeze_cfg,
            mode=FUZZY_INFERENCE_MODE,
            device=self.device,
            default_output=0.0,
        )
        self.fars_fuzzy = GeneralFuzzyTorch(
            build_fars_vd_config(FUZZY_INFERENCE_MODE),
            mode=FUZZY_INFERENCE_MODE,
            device=self.device,
            default_output=0.0,
        )
        # PBRS potential buffers
        self._prev_progress_potential = torch.zeros(self.num_envs, device=self.device)
        self._prev_alignment_potential = torch.zeros(self.num_envs, device=self.device)
        self._fars_prev_pos = self._robot.data.root_pos_w.clone()
        # optional distance potential
        self._fars_prev_dist_phi = -torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        self._fars_prev_align_phi = torch.zeros(self.num_envs, device=self.device)

        self._hold_pos_w = self.gate_centers[torch.arange(self.num_envs, device=self.device), self._hold_gate_idx]

        # traversal diagnostics
        self._dbg_clear = torch.zeros(self.num_envs, device=self.device)
        self._dbg_urg = torch.zeros(self.num_envs, device=self.device)
        self._dbg_gate_cm = torch.zeros(self.num_envs, device=self.device)
        self._dbg_fold = torch.zeros(self.num_envs, device=self.device)
        self._metric_last: dict[str, float] = {}

        self.last_ep = {
            k: torch.zeros(self.num_envs, device=self.device)
            for k in (
                "goal_reached",
                "collided",
                "contact",
                "out_of_bounds",
                "time_out",
                "ep_len",
                "gates_passed",
                "gates_fit",
                "gates_total",
            )
        }

        self._debug_fuzzy = os.environ.get("FLRS_DEBUG", "0") == "1"
        self._debug_step = 0
        self._flrs_fold_response_s = float(os.environ.get("FLRS_FOLD_RESPONSE_S", "0.40"))
        self._flrs_gate_half_depth_m = float(os.environ.get("FLRS_GATE_HALF_DEPTH_M", "0.2"))
        self._flrs_clearance_safety_m = float(os.environ.get("FLRS_CLEARANCE_SAFETY_M", "0.015"))
        if self._flrs_fold_response_s <= 0:
            raise ValueError("FLRS_FOLD_RESPONSE_S must be positive")
        if FOLD_WIDTH_RANGE_M <= 0:
            raise ValueError("FOLD_WIDTH_RANGE_M must be positive")

        self._episode_sums = {
            name: torch.zeros(
                self.num_envs,
                device=self.device,
            )
            for name in (
                "collision_penalty",
                "progress_reward",
                "hovering_at_goal_reward",
                "gate_passed_reward",
                "proper_squeezing_reward",
                "action_smoothness",
                "alignment_aux",
                "fold_error",  # mean |fold - target| while holding a gate
            )
        }
        # Running sum of fold tracking error (for logging mean fold quality).
        self._fold_err_sum = torch.zeros(self.num_envs, device=self.device)
        self._fold_err_count = torch.zeros(self.num_envs, device=self.device)

        # Contact, collision, and fit-margin geometry
        body_regex = (
            "base_link|"
            "Leg_Link1|Propeller_Link1|"
            "Leg_Link2|Propeller_Link2|"
            "Leg_Link3|Propeller_Link3|"
            "Leg_Link4|Propeller_Link4"
        )

        self._base_id, _ = self._contact_sensor.find_bodies(body_regex)

        fit_body_ids, _ = self._robot.find_bodies(body_regex)

        self._fit_body_ids = torch.as_tensor(
            fit_body_ids,
            dtype=torch.long,
            device=self.device,
        )

        self._robot_joint_pos = self._robot.data.default_joint_pos.clone()

        self._collision = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        self._collision_latch = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # Episode metrics
        self._gate_pass_flags = torch.zeros(
            self.num_envs,
            self.max_num_gates,
            dtype=torch.bool,
            device=self.device,
        )

        self._gate_fit_flags = torch.zeros(
            self.num_envs,
            self.max_num_gates,
            dtype=torch.bool,
            device=self.device,
        )

        # Physical gate size (cm) of the gate passed at each route slot, for per-size metrics.
        self._gate_pass_size_cm = torch.zeros(
            self.num_envs,
            self.max_num_gates,
            device=self.device,
        )

        self._final_goal_reached_flag = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # Randomization sequences
        self._sobol_gates_pos_y = torch.quasirandom.SobolEngine(
            dimension=self.num_gates,
            scramble=True,
        )

        self._sobol_gates_yaw_angle = torch.quasirandom.SobolEngine(
            dimension=self.num_gates,
            scramble=True,
        )

        self._sobol_robot = torch.quasirandom.SobolEngine(
            dimension=4,
            scramble=True,
        )

        self.set_debug_vis(self.cfg.debug_vis)

        # DPBA auxiliary value function
        self._advice_vf = _AdviceValueFn(in_dim=4, hidden=ADVICE_VF_HIDDEN).to(self.device)
        self._advice_vf_optim = torch.optim.Adam(self._advice_vf.parameters(), lr=ADVICE_VF_LR)

        self._previous_advice_features = torch.zeros(self.num_envs, 4, device=self.device)
        self._episode_sums["advice_vf_td_loss"] = torch.zeros(self.num_envs, device=self.device)

    # ==================================================================================
    # Scene
    # ==================================================================================

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self.gate_01 = RigidObject(self.cfg.gate_01_cfg)
        self.gate_02 = RigidObject(self.cfg.gate_02_cfg)
        self.gate_03 = RigidObject(self.cfg.gate_03_cfg)
        self.gate_04 = RigidObject(self.cfg.gate_04_cfg)
        self.gate_05 = RigidObject(self.cfg.gate_05_cfg)

        self.scene.rigid_objects["gate_01"] = self.gate_01
        self.scene.rigid_objects["gate_02"] = self.gate_02
        self.scene.rigid_objects["gate_03"] = self.gate_03
        self.scene.rigid_objects["gate_04"] = self.gate_04
        self.scene.rigid_objects["gate_05"] = self.gate_05

        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ==================================================================================
    # Actions
    # ==================================================================================

    def _pre_physics_step(self, actions: torch.Tensor):
        self._raw_actions = torch.clamp(actions, -1.0, 1.0)

        max_vx = 2.5  # 1.5
        max_vz = 0.75  # 0.25
        max_yawrate = torch.deg2rad(torch.tensor(90.0, device=self.device))
        max_inclination = torch.deg2rad(torch.tensor(22.0, device=self.device))

        vx_throttle = (self._raw_actions[:, 0] + 1.0) / 2.0
        angle = max_inclination * self._raw_actions[:, 1]
        v_x = vx_throttle * torch.cos(angle) * max_vx
        v_z = vx_throttle * torch.sin(angle) * max_vz / torch.sin(max_inclination)
        yaw_rate = self._raw_actions[:, 2] * max_yawrate
        self._last_yaw_rate_cmd = yaw_rate.clone()  # true commanded yaw rate, pre-rotation

        lin_vel_b = torch.stack([v_x, torch.zeros_like(v_x), v_z], dim=1)
        ang_vel_b = torch.stack([torch.zeros_like(yaw_rate), torch.zeros_like(yaw_rate), yaw_rate], dim=1)
        self._vel_commands = torch.cat(
            [
                quat_apply(self._robot.data.root_quat_w, lin_vel_b),
                quat_apply(self._robot.data.root_quat_w, ang_vel_b),
            ],
            dim=1,
        )

        self._robot_joint_pos = self._robot.data.joint_pos.clone()
        self._robot_joint_vel = self._robot.data.joint_vel.clone()

        if self._actions.shape[1] > 3:
            self._actions[:, 3] = self._raw_actions[:, 3]
            a = self._actions[:, 3] * math.radians(45.0)
            self._robot_joint_pos[:, 0] = a
            self._robot_joint_pos[:, 1] = -a
            self._robot_joint_pos[:, 2] = -a
            self._robot_joint_pos[:, 3] = a
            self._robot_joint_pos[:, 4] = -130
            self._robot_joint_pos[:, 5] = 130
            self._robot_joint_pos[:, 6] = 130
            self._robot_joint_pos[:, 7] = -130
        else:
            a = math.radians(DEFAULT_SQUEEZE_ANGLE_DEG)
            self._robot_joint_pos[:, 0] = -a
            self._robot_joint_pos[:, 1] = -a
            self._robot_joint_pos[:, 2] = a
            self._robot_joint_pos[:, 3] = a

    def _apply_action(self):
        self._robot.write_root_velocity_to_sim(self._vel_commands)
        self._robot.set_joint_position_target(self._robot_joint_pos)

    # ==================================================================================
    # Observations
    # ==================================================================================

    def _get_current_entity_indices(self) -> torch.Tensor:
        env_ids = torch.arange(self.num_envs, device=self.device)
        return self.gate_order_per_env[env_ids, self._active_gate_idx]

    def _set_nav_desired_pos_w(self) -> None:
        """Navigation target: exit waypoint while clearing a crossed gate, else active goal.

        After plane-cross (hold < active) the sparse pass has already fired, but the body
        may still be inside the opening. Aim at
            gate_center[hold] + EXIT_CLEARANCE_M * route_normal[hold]
        so the goal stays *ahead* along the pass (no reverse pull toward the mid-plane).
        Once the body envelope exits, hold catches up and the target becomes the next gate.
        """
        ids = torch.arange(self.num_envs, device=self.device)
        hold_slot = self._hold_gate_idx.clamp(max=self.max_route_len - 1)
        active_slot = self._active_gate_idx.clamp(max=self.max_route_len - 1)
        hold_ent = self.gate_order_per_env[ids, hold_slot]
        active_ent = self.gate_order_per_env[ids, active_slot]

        # Default: active entity center (next gate or final goal).
        next_pt = self.gate_centers[ids, active_ent]

        # Exit waypoint for physical gates still being cleared.
        n = self.route_normals_w[ids, hold_slot]
        n = n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp_min(1e-6)
        exit_pt = self.gate_centers[ids, hold_ent.clamp(max=self.num_gates - 1)] + (EXIT_CLEARANCE_M * n)

        exiting = self._hold_gate_idx < self._active_gate_idx
        hold_is_gate = hold_ent < self.num_gates
        use_exit = exiting & hold_is_gate

        self._desired_pos_w = torch.where(use_exit.unsqueeze(-1), exit_pt, next_pt)

    def _get_observations(self) -> dict:
        agent_pos_w = self._robot.data.root_state_w[:, :3]
        agent_rot_w = self._robot.data.root_state_w[:, 3:7]
        num_envs = agent_pos_w.shape[0]

        self._set_nav_desired_pos_w()

        desired_pos_b, _ = subtract_frame_transforms(agent_pos_w, agent_rot_w, self._desired_pos_w)
        rel_positions = self.get_relative_positions_to_active_gate(
            agent_pos_w=agent_pos_w,
            agent_rot_w=agent_rot_w,
            gate_corners=self.gate_corners,
            active_gate_idx=self._active_gate_idx,
        )

        obs = torch.cat((desired_pos_b, rel_positions.reshape(num_envs, 12)), dim=-1)
        if obs.shape != (num_envs, 15):
            raise RuntimeError(f"Expected 15-D shared observation; got {tuple(obs.shape)}")
        return {"policy": obs}

    # ==================================================================================
    # Rewards
    # ==================================================================================

    def _compute_pbrs_reward_terms(self, distance, center_alignment, heading_alignment, squeeze_amount):
        """Uploaded PBRS reward adapted to this environment's shared geometry.

        Uses zero-initialized previous potentials and the source final-stage
        mask. No terminal-potential correction is added in this port.
        """
        alignment_quality = torch.clamp(0.7 * center_alignment + 0.3 * heading_alignment, 0.0, 1.0)
        progress_potential = torch.exp(-distance)
        alignment_potential = alignment_quality * torch.exp(-1.8 * distance)
        progress_reward = PBRS_REWARD_GAMMA * progress_potential - self._prev_progress_potential
        alignment_reward = PBRS_REWARD_GAMMA * alignment_potential - self._prev_alignment_potential
        self._prev_progress_potential = progress_potential.detach().clone()
        self._prev_alignment_potential = alignment_potential.detach().clone()

        if IS_SQUEEZE:
            # Dense shaping uses the active gate, with the common fit metric.
            fit_margin, _, _ = self._compute_fit_margin_for_route_slot(self._active_gate_idx)
            near_gate = (distance <= 2.0).float()
            far_from_gate = (distance > 2.0).float()
            gate_zone_weight = torch.exp(-(distance / 2.0).square())
            squeeze_reward = (
                -5.0 * far_from_gate * squeeze_amount * self.step_dt
                - 30.0 * near_gate * torch.relu(-fit_margin) * self.step_dt
                + 3.0 * gate_zone_weight * torch.sigmoid(25.0 * fit_margin) * self.step_dt
            )
        else:
            squeeze_reward = torch.zeros_like(distance)
        return progress_reward, 0.8 * alignment_reward, squeeze_reward, progress_potential

    def _get_rewards(self) -> torch.Tensor:
        self._update_gate_progress()

        # Hold the old gate until the padded body envelope exits its directed slab.
        _ids = torch.arange(self.num_envs, device=self.device)
        _hold_ent = self.gate_order_per_env[_ids, self._hold_gate_idx]
        _hold_state = self._traversal_state(self._hold_gate_idx)
        _advance = (self._hold_gate_idx < self._active_gate_idx) & _hold_state["exited"]
        self._hold_gate_idx = torch.where(_advance, self._hold_gate_idx + 1, self._hold_gate_idx)
        _hold_ent = self.gate_order_per_env[_ids, self._hold_gate_idx]
        self._hold_pos_w = self.gate_centers[_ids, _hold_ent].clone()

        # Nav target: exit waypoint while hold lags active; else next gate / goal.
        self._set_nav_desired_pos_w()

        pos_w = self._robot.data.root_pos_w
        agent_rot_w = self._robot.data.root_state_w[:, 3:7]

        distance_to_goal = torch.linalg.norm(self._desired_pos_w - pos_w, dim=1)
        distance_to_goal_mapped = torch.exp(-distance_to_goal)

        is_final_goal = (self._active_gate_idx >= (self.route_lengths - 1)).float()
        not_final_goal = 1.0 - is_final_goal

        progressed = self._active_gate_idx > self._prev_active_gate_idx
        gate_passed = progressed & (self._prev_active_gate_idx < (self.route_lengths - 1))

        if IS_SQUEEZE:
            squeeze_amount, _ = self._get_squeeze_state()
            # Evaluate the event against the previous route slot: the gate crossed.
            fit_margin, _, _ = self._compute_fit_margin_for_route_slot(self._prev_active_gate_idx)
            is_fit_enough = fit_margin >= 0.0
            reward_pass_through_gate = (
                GATE_PASS_REWARD * (gate_passed & is_fit_enough).float()
                + UNFIT_GATE_PASS_PENALTY * (gate_passed & ~is_fit_enough).float()
            )
            if not USE_FIT_EVENT:
                reward_pass_through_gate = GATE_PASS_REWARD * gate_passed.float()
            squeeze_distance_to_goal = torch.linalg.norm(self._hold_pos_w - pos_w, dim=1)

            # Traversal diagnostics (still useful for logging / debug)
            st_hold = self._traversal_state(self._hold_gate_idx)
            st_act = self._traversal_state(self._active_gate_idx)
            active_clearance = st_act["clearance"]
            self._dbg_clear = st_hold["clearance"].detach()
            self._dbg_urg = st_hold["urgency"].detach()
            self._dbg_gate_cm = st_hold["gate_cm"].detach()
            self._dbg_fold = squeeze_amount.detach()
        else:
            squeeze_amount = torch.zeros_like(distance_to_goal)
            fit_margin = torch.zeros_like(distance_to_goal)
            is_fit_enough = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            reward_pass_through_gate = GATE_PASS_REWARD * gate_passed.float()
            squeeze_distance_to_goal = distance_to_goal
            active_clearance = torch.full_like(distance_to_goal, 0.15)
        if COLLISION_SCALES_WITH_TIME:
            remaining_s = (self.max_episode_length - self.episode_length_buf).clamp_min(0).float() * self.step_dt
            collision_penalty = (COLLISION_REWARD - TIME_PENALTY_RATE * remaining_s) * self._collision.float()
        else:
            collision_penalty = COLLISION_REWARD * self._collision.float()

        final_goal_reward = FINAL_GOAL_REWARD_SCALE * distance_to_goal_mapped * is_final_goal * self.step_dt

        (
            approach_alignment,
            _,
            center_alignment,
            _,
            heading_align,
        ) = self._compute_gate_alignment_features(
            pos_w=pos_w,
            agent_rot_w=agent_rot_w,
        )

        # Far away the approach direction matters, near the gate the centering matters.
        w_near = torch.clamp((1.5 - distance_to_goal) / 1.0, 0.0, 1.0)
        alignment_quality = torch.clamp(
            (1.0 - w_near) * approach_alignment + w_near * center_alignment,
            0.0,
            1.0,
        )

        fuzzy_distance = torch.clamp(distance_to_goal, 0.0, 5.0)
        to_goal_vec = self._desired_pos_w - pos_w
        closing_speed = self._get_closing_speed_to_goal(
            to_goal_vec / (torch.linalg.norm(to_goal_vec, dim=-1, keepdim=True) + 1e-8)
        )
        align_aux = torch.zeros_like(distance_to_goal)

        if REWARD_MODE == "FLRS":
            # Direct fuzzy approach reward (distance, closing_speed, alignment)
            closing_speed_clamped = torch.clamp(closing_speed, -3.0, 3.0)
            approach_r = self.fuzzy_approach.compute_reward(
                distance=fuzzy_distance,
                closing_speed=closing_speed_clamped,
                alignment_quality=alignment_quality,
            )
            progress_reward = FUZZY_APPROACH_SCALE * approach_r * self.step_dt

            # Direct fuzzy squeeze reward (distance_to_gate_center, σ)
            if USE_FUZZY_SQUEEZE and IS_SQUEEZE:
                squeeze_dist = torch.clamp(squeeze_distance_to_goal, 0.0, 2.0)
                fit_margin_now, _, _ = self._compute_fit_margin_for_route_slot(self._hold_gate_idx)
                fit_margin_now = torch.clamp(fit_margin_now, -0.15, 0.20)
                squeeze_r = self.fuzzy_squeeze.compute_reward(
                    distance_to_gate_center=squeeze_dist,
                    squeeze_amount=squeeze_amount,
                    fit_margin=fit_margin_now,
                )
                squeeze_reward = FOLD_TRACK_SCALE * squeeze_r * self.step_dt
            else:
                squeeze_reward = torch.zeros_like(distance_to_goal)

        elif REWARD_MODE == "PBRS":
            progress_reward, align_aux, pbrs_squeeze_reward, approach_rate = self._compute_pbrs_reward_terms(
                distance_to_goal, center_alignment, heading_align, squeeze_amount
            )
            squeeze_reward = torch.zeros_like(distance_to_goal)
        elif REWARD_MODE == "DPBA":
            # Classic distance + alignment potentials (same as PBRS navigation part)
            progress_potential = torch.exp(-distance_to_goal)
            alignment_potential = alignment_quality * torch.exp(-1.8 * distance_to_goal)

            progress_reward = REWARD_GAMMA * progress_potential - self._prev_progress_potential
            align_aux = 0.8 * (REWARD_GAMMA * alignment_potential - self._prev_alignment_potential)

            self._prev_progress_potential = progress_potential.detach().clone()
            self._prev_alignment_potential = alignment_potential.detach().clone()

            # Morphology shaping via learned advice VF
            if IS_SQUEEZE:
                fit_margin_now, _, _ = self._compute_fit_margin_for_route_slot(self._hold_gate_idx)
                squeeze_reward = self._advice_vf_shaping_step(
                    distance_to_goal=distance_to_goal,
                    fit_margin=fit_margin_now,
                    squeeze_amount=squeeze_amount,
                    is_final_goal=is_final_goal,
                )
            else:
                squeeze_reward = torch.zeros_like(distance_to_goal)

        else:
            # ---- FARS baseline (authors' is_fuzzy=True path) -----------------------
            # dense = fuzzy(d, |v|) * step_dt   [no distance PBRS when fuzzy is on]
            # align = exp(-15*d) * (γ Φ' − Φ),  Φ = |n · u_to_gate|
            if FARS_USE_CLOSING_SPEED:
                speed = torch.clamp(closing_speed, min=0.0, max=FARS_V_MAX)
            else:
                speed = torch.clamp(
                    torch.linalg.norm(self._robot.data.root_lin_vel_b, dim=1),
                    max=FARS_V_MAX,
                )
            approach_rate = self.fars_fuzzy.compute_reward(
                distance=fuzzy_distance,
                velocity=speed,
            )
            fuzzy_term = FARS_VD_SCALE * approach_rate * self.step_dt

            # Optional (off by default): authors only use distance PBRS when is_fuzzy=False.
            if FARS_USE_DISTANCE_PBRS:
                phi_dist = -distance_to_goal
                dist_pbrs = FARS_DISTANCE_PBRS_SCALE * (PBRS_GAMMA * phi_dist - self._fars_prev_dist_phi)
                self._fars_prev_dist_phi = phi_dist.detach().clone()
            else:
                dist_pbrs = torch.zeros_like(distance_to_goal)

            progress_reward = fuzzy_term + dist_pbrs

            # Authors' alignment: Φ = |n·u|, weight exp(-15*d), PBRS difference.
            def _fars_align_phi(p_w):
                _, _, _, rn, _ = self._compute_gate_alignment_features(pos_w=p_w, agent_rot_w=agent_rot_w)
                vec = self._desired_pos_w - p_w
                d = torch.linalg.norm(vec, dim=-1)
                unit = vec / (d.unsqueeze(-1) + 1e-8)
                return torch.abs(torch.sum(rn * unit, dim=-1))

            phi_align = _fars_align_phi(pos_w)
            # Store previous phi on prev pose eval: use last step's stored value.
            if not hasattr(self, "_fars_prev_align_phi"):
                self._fars_prev_align_phi = phi_align.detach().clone()
            align_aux = (
                FARS_ALIGN_SCALE
                * torch.exp(-15.0 * distance_to_goal)
                * (PBRS_GAMMA * phi_align - self._fars_prev_align_phi)
            )
            self._fars_prev_align_phi = phi_align.detach().clone()

            squeeze_reward = torch.zeros_like(distance_to_goal)
        # Shared squeeze handling (new design)
        if REWARD_MODE == "PBRS":
            squeeze_reward = pbrs_squeeze_reward
        elif REWARD_MODE != "FLRS" and USE_FUZZY_SQUEEZE and IS_SQUEEZE:
            # For BS: reuse the same new direct squeeze fuzzy system
            squeeze_dist = torch.clamp(squeeze_distance_to_goal, 0.0, 2.0)
            fit_margin_now, _, _ = self._compute_fit_margin_for_route_slot(self._hold_gate_idx)
            fit_margin_now = torch.clamp(fit_margin_now, -0.15, 0.20)
            squeeze_r = self.fuzzy_squeeze.compute_reward(
                distance_to_gate_center=squeeze_dist,
                squeeze_amount=squeeze_amount,
                fit_margin=fit_margin_now,
            )
            squeeze_reward = FOLD_TRACK_SCALE * squeeze_r * self.step_dt
        elif REWARD_MODE != "FLRS":
            squeeze_reward = torch.zeros_like(distance_to_goal)

        if self._debug_fuzzy:
            self._debug_step += 1
            if self._debug_step % 25 == 0:
                i = 0
                if IS_SQUEEZE:
                    if st_hold["urgency"].max() > 0.05:
                        i = int(torch.argmax(st_hold["urgency"]).item())  # a gate is imminent
                    else:
                        i = int(torch.argmin(st_hold["clearance"]).item())
                gain = locals().get("approach_rate", progress_reward)
                print(
                    f"[approach][env {i}] mode={REWARD_MODE} dist={fuzzy_distance[i].item():.2f} "
                    f"align={alignment_quality[i].item():.2f} "
                    f"clear={active_clearance[i].item():.3f} "
                    f"progress_r={progress_reward.detach()[i].item():.4f}"
                )
                if IS_SQUEEZE:
                    print(
                        f"[fold][env {i}] slot={self._hold_gate_idx[i].item()} "
                        f"fold={squeeze_amount[i].item():.2f} "
                        f"req={self._required_fold(st_hold, squeeze_amount)[i].item():.2f} urg={st_hold['urgency'][i].item():.2f} "
                        f"gate={st_hold['gate_cm'][i].item():.0f}cm clear={st_hold['clearance'][i].item():.3f} "
                        f"span_y={st_hold['span_y'][i].item():.3f} "
                        f"squeeze_r={squeeze_reward.detach()[i].item():.4f}"
                    )

        da = self._raw_actions - self.prev_action
        action_smoothness = -0.5 * torch.linalg.norm(da, dim=-1) * self.step_dt
        time_penalty = -TIME_PENALTY_RATE * self.step_dt

        squeeze_term = (
            squeeze_reward
            * (
                not_final_goal.bool()
                | ((self._hold_gate_idx < (self.route_lengths - 1)) & (self._hold_gate_idx < self._active_gate_idx))
            ).float()
        )

        if REWARD_MODE == "PBRS":
            # PBRS baseline uses its own final-stage squeeze mask.
            squeeze_term = not_final_goal * squeeze_reward

        rewards = {
            "collision_penalty": collision_penalty,
            "progress_reward": not_final_goal * (progress_reward + time_penalty),
            "hovering_at_goal_reward": final_goal_reward,
            "gate_passed_reward": reward_pass_through_gate,
            "proper_squeezing_reward": squeeze_term,
            "action_smoothness": action_smoothness,
            "alignment_aux": not_final_goal * align_aux,
            "fold_error": torch.zeros_like(distance_to_goal),  # logged via _fold_err_sum
        }

        reward = torch.stack(tuple(rewards.values()), dim=0).sum(dim=0)

        for name, value in rewards.items():
            self._episode_sums[name] += value

        if gate_passed.any():
            passed_ids = torch.nonzero(gate_passed, as_tuple=False).squeeze(-1)
            passed_gate_idx = self._prev_active_gate_idx[passed_ids]
            self._gate_pass_flags[passed_ids, passed_gate_idx] = True
            self._gate_fit_flags[passed_ids, passed_gate_idx] = is_fit_enough[passed_ids]
            # Record PHYSICAL gate size (route slots are permuted every reset).
            _ent = self.gate_order_per_env[passed_ids, passed_gate_idx].clamp(max=self.num_gates - 1)
            self._gate_pass_size_cm[passed_ids, passed_gate_idx] = self.gate_sizes_cm[passed_ids, _ent]

        self._prev_active_gate_idx[:] = self._active_gate_idx.clone()
        self._final_goal_reached_flag |= (
            is_final_goal.bool() & (distance_to_goal <= GOAL_REACHED_RADIUS_M) & ~self._collision
        )
        self.prev_action = self._raw_actions.detach().clone()
        self._fars_prev_pos = pos_w.clone()

        return reward

    # ==================================================================================
    # Termination
    # ==================================================================================

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._update_gate_progress()
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        time_out = torch.logical_or(distance_to_goal > 15.0, time_out)

        cf = self._contact_sensor.data.net_forces_w_history[:, :, self._base_id, :]
        cf = torch.nan_to_num(cf, nan=0.0, posinf=0.0, neginf=0.0)
        max_cf = torch.linalg.vector_norm(cf, dim=-1).amax(dim=(1, 2))

        # Latch: once an env sees any non-zero contact, remember it.
        self._collision_latch = self._collision_latch | (max_cf > 0.5)
        contact_collision = self._collision_latch

        z = self._robot.data.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        out_of_bounds = (z < 0.2) | (z > 5.0)

        died = contact_collision | out_of_bounds
        died &= self.episode_length_buf >= 5

        self._collision = died
        return died, time_out

    # ==================================================================================
    # Path-facing yaw (first approach into each physical gate)
    # ==================================================================================

    def _path_facing_yaws(self, layout_xy: torch.Tensor, order: list[int]) -> torch.Tensor:
        first_dir = torch.zeros(self.num_gates, 2, device=self.device)
        seen: set[int] = set()
        for k, g in enumerate(order):
            if g in seen:
                continue
            seen.add(g)
            if k == 0:
                d = layout_xy[order[k + 1]] - layout_xy[g]
            else:
                # face first approach into this gate
                d = layout_xy[g] - layout_xy[order[k - 1]]
            first_dir[g] = d
        for g in range(self.num_gates):
            if torch.linalg.norm(first_dir[g]) < 1e-6:
                first_dir[g, 0] = 1.0
        # USD opens along +X. If asset opens +Y: subtract 0.5*pi
        return torch.atan2(first_dir[:, 1], first_dir[:, 0])

    # ==================================================================================
    # Per-occurrence pass normals = physical opening oriented by travel direction
    # ==================================================================================

    def _build_route_normals_for_env(self, env_id: int, order_t: torch.Tensor, rlen: int) -> None:
        """
        order_t includes final_goal_idx as last entry.
        Pass normal at each route slot is the physical aperture normal,
        oriented to match the local direction of travel (average of the
        incoming and outgoing tangents) so entries and exits agree even on
        return visits through the same physical gate.
        """
        self.route_normals_w[env_id].zero_()
        self.route_dir_signs[env_id].fill_(1.0)
        centers = self.gate_centers[env_id]

        for pos in range(max(rlen - 1, 0)):
            cur = int(order_t[pos].item())

            # Physical normal from corners (matches yaw / opening)
            c = self.gate_corners[env_id, cur]
            w = c[1] - c[0]
            h = c[3] - c[0]
            phys = torch.cross(w, h, dim=0)
            phys_xy = phys.clone()
            phys_xy[2] = 0.0
            pn = torch.linalg.norm(phys_xy)

            if pn < 1e-6:
                phys_n = torch.tensor([1.0, 0.0, 0.0], device=self.device)
            else:
                phys_n = phys_xy / pn

            have_prev = pos > 0
            have_next = pos < (rlen - 2)

            tangent = torch.zeros(3, device=self.device)

            if have_prev:
                prv = int(order_t[pos - 1].item())
                vin = centers[cur] - centers[prv]
                vin = vin.clone()
                vin[2] = 0.0
                nin = torch.linalg.norm(vin)
                if nin > 1e-6:
                    tangent += vin / nin

            if have_next:
                nxt = int(order_t[pos + 1].item())
                vout = centers[nxt] - centers[cur]
                vout = vout.clone()
                vout[2] = 0.0
                nout = torch.linalg.norm(vout)
                if nout > 1e-6:
                    tangent += vout / nout

            tn = torch.linalg.norm(tangent)
            if tn < 1e-6:
                tangent_n = phys_n
            else:
                tangent_n = tangent / tn

            if torch.dot(phys_n, tangent_n) < 0.0:
                route_n = -phys_n
                sign = -1.0
            else:
                route_n = phys_n
                sign = 1.0

            self.route_normals_w[env_id, pos] = route_n
            self.route_dir_signs[env_id, pos] = sign

        if rlen >= 2:
            self.route_normals_w[env_id, rlen - 1] = self.route_normals_w[env_id, rlen - 2]
            self.route_dir_signs[env_id, rlen - 1] = self.route_dir_signs[env_id, rlen - 2]

    # ==================================================================================
    # Reset
    # ==================================================================================

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        n_envs = len(env_ids)

        # Episode logging and clearing
        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[env_ids] - self._robot.data.root_pos_w[env_ids],
            dim=1,
        ).mean()

        extras = {}
        for key, values in self._episode_sums.items():
            extras[f"Episode_Reward/{key}"] = values[env_ids].mean() / self.max_episode_length_s
            values[env_ids] = 0.0

        self.extras["log"] = dict(extras)
        self.extras["log"].update(
            {
                "Episode_Termination/time_out": torch.count_nonzero(self.reset_time_outs[env_ids]).item(),
                "Metrics/final_distance_to_goal": final_distance_to_goal.item(),
            }
        )

        # ---- per-gate pass-rate logging ----
        route_lengths_reset = self.route_lengths[env_ids]
        gate_flags_reset = self._gate_pass_flags[env_ids]

        for g in range(self.max_num_gates):
            gate_exists_mask = (route_lengths_reset - 1) > g
            if gate_exists_mask.any():
                pass_rate_g = gate_flags_reset[gate_exists_mask, g].float().mean().item()
                self.extras["log"][f"Metrics/gate_{g}_pass_rate"] = pass_rate_g
                fit_rate_g = self._gate_fit_flags[env_ids][gate_exists_mask, g].float().mean().item()
                self.extras["log"][f"Metrics/gate_{g}_fit_pass_rate"] = fit_rate_g

        # ---- final goal reached logging ----
        self.extras["log"]["Metrics/final_goal_reached_rate"] = (
            self._final_goal_reached_flag[env_ids].float().mean().item()
        )

        # ---- per-PHYSICAL-size metrics (route slots are permuted every reset) ----
        # rl_games' observer requires every logged key in EVERY reset batch, so each key below
        # is always written: counts are 0 when empty, means carry the last known value.
        for s in sorted(set(GATE_ASSET_GAP_SIZES_CM)):
            size_mask = gate_flags_reset & (self._gate_pass_size_cm[env_ids] == s)
            self._log_metric(
                f"Metrics/fit_pass_rate_{int(s)}cm",
                self._gate_fit_flags[env_ids][size_mask].float().mean().item() if size_mask.any() else None,
            )
        self._log_metric("Metrics/collision_rate", self._collision[env_ids].float().mean().item())
        # Mean fold tracking error while holding gates (lower is better for FLRS).
        fold_counts = self._fold_err_count[env_ids]
        fold_means = torch.where(
            fold_counts > 0,
            self._fold_err_sum[env_ids] / fold_counts.clamp_min(1.0),
            torch.zeros_like(fold_counts),
        )
        self._log_metric(
            "Metrics/mean_fold_tracking_error",
            fold_means.mean().item() if fold_counts.sum() > 0 else None,
        )
        self._fold_err_sum[env_ids] = 0.0
        self._fold_err_count[env_ids] = 0.0
        # Collisions that happen while a gate is imminent/overlapping: were they at positive
        # clearance (envelope underestimates the real body) or negative (truly did not fit)?
        near_gate_col = self._collision[env_ids] & (self._dbg_urg[env_ids] > 0.3)
        for s in sorted(set(GATE_ASSET_GAP_SIZES_CM)):
            m = near_gate_col & (self._dbg_gate_cm[env_ids] == s)
            has = bool(m.any())
            self._log_metric(f"Metrics/collision_near_gate_{int(s)}cm", float(m.float().sum().item()))
            self._log_metric(
                f"Metrics/clearance_at_collision_{int(s)}cm",
                self._dbg_clear[env_ids][m].mean().item() if has else None,
            )
            self._log_metric(
                f"Metrics/fold_at_collision_{int(s)}cm",
                self._dbg_fold[env_ids][m].mean().item() if has else None,
            )
        self._gate_pass_size_cm[env_ids] = 0.0

        # Reset episode flags
        # ---- per-episode outcome snapshot (read by eval scripts right after env.step) ----
        died = self._collision[env_ids]
        latch = self._collision_latch[env_ids]
        self.last_ep["goal_reached"][env_ids] = self._final_goal_reached_flag[env_ids].float()
        self.last_ep["collided"][env_ids] = died.float()
        self.last_ep["contact"][env_ids] = (died & latch).float()
        self.last_ep["out_of_bounds"][env_ids] = (died & ~latch).float()
        self.last_ep["time_out"][env_ids] = self.reset_time_outs[env_ids].float()
        self.last_ep["ep_len"][env_ids] = self.episode_length_buf[env_ids].float()
        self.last_ep["gates_passed"][env_ids] = self._gate_pass_flags[env_ids].float().sum(1)
        self.last_ep["gates_fit"][env_ids] = (
            (self._gate_pass_flags[env_ids] & self._gate_fit_flags[env_ids]).float().sum(1)
        )
        self.last_ep["gates_total"][env_ids] = (self.route_lengths[env_ids] - 1).float()
        self._gate_pass_flags[env_ids] = False
        self._gate_fit_flags[env_ids] = False
        self._final_goal_reached_flag[env_ids] = False

        # Simulator + action buffers
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        self._actions[env_ids] = 0.0
        self._raw_actions[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0

        # Route state reset
        self.gate_order_per_env[env_ids] = self.final_goal_idx
        self.route_lengths[env_ids] = 0
        self.route_normals_w[env_ids] = 0.0
        self.route_dir_signs[env_ids] = 1.0

        self._active_gate_idx[env_ids] = 0
        self._prev_active_gate_idx[env_ids] = 0
        self._hold_gate_idx[env_ids] = 0

        self._collision[env_ids] = False
        self._collision_latch[env_ids] = False
        self._just_reset[env_ids] = True
        self._fold_err_sum[env_ids] = 0.0
        self._fold_err_count[env_ids] = 0.0
        # Route selection and gate placement
        default_gates = [
            self.gate_01.data.default_root_state[env_ids].clone(),
            self.gate_02.data.default_root_state[env_ids].clone(),
            self.gate_03.data.default_root_state[env_ids].clone(),
            self.gate_04.data.default_root_state[env_ids].clone(),
            self.gate_05.data.default_root_state[env_ids].clone(),
        ]

        if RANDOMIZE_ROUTE_EACH_RESET:
            route_rand = torch.randint(0, len(self.route_names), (n_envs,), device=self.device)
        else:
            route_rand = torch.full(
                (n_envs,),
                self.route_names.index(DEFAULT_ROUTE_NAME),
                dtype=torch.long,
                device=self.device,
            )

        u_y = torch.rand(n_envs, self.num_gates, device=self.device)
        u_x = torch.rand(n_envs, self.num_gates, device=self.device)
        rand_y = -GATE_POSITION_Y_RANDOMIZATION_M / 2 + u_y * GATE_POSITION_Y_RANDOMIZATION_M
        rand_x = -GATE_POSITION_Y_RANDOMIZATION_M / 2 + u_x * GATE_POSITION_Y_RANDOMIZATION_M
        sobol_yaw = torch.rand(n_envs, self.num_gates, device=self.device)
        yaw_rads = torch.zeros(n_envs, self.num_gates, device=self.device)

        for local_i, env_id in enumerate(env_ids):
            route_name = self.route_names[route_rand[local_i].item()]
            route = ROUTE_TEMPLATES_5G[route_name]
            layout_xy = torch.tensor(
                FIVE_GATE_LAYOUTS[route["layout"]],
                device=self.device,
                dtype=torch.float32,
            )

            order = route["order"] + [self.final_goal_idx]
            order_t = torch.tensor(order, dtype=torch.long, device=self.device)
            self.gate_order_per_env[env_id, : len(order)] = order_t
            self.route_lengths[env_id] = len(order)

            for g in range(self.num_gates):
                default_gates[g][local_i, 0] = layout_xy[g, 0] + rand_x[local_i, g]
                default_gates[g][local_i, 1] = layout_xy[g, 1] + rand_y[local_i, g]
                default_gates[g][local_i, 2] = 0.0

            if FACE_GATES_ALONG_PATH:
                yaw = self._path_facing_yaws(layout_xy, route["order"])
                if FORCE_GATE0_YAW_ZERO:
                    yaw[0] = 0.0
                yaw_rads[local_i] = yaw
            else:
                yaw_rads[local_i] = 0.0

        if ENABLE_GATE_YAW_NOISE:
            yaw_noise = (-GATE_YAW_NOISE_DEG + sobol_yaw * (2.0 * GATE_YAW_NOISE_DEG)) * math.pi / 180.0
            yaw_rads = yaw_rads + yaw_noise
            if FORCE_GATE0_YAW_ZERO:
                yaw_rads[:, 0] = 0.0

        for gs in default_gates:
            gs[:, :3] += self._terrain.env_origins[env_ids]

        # Physical gate sizes per slot
        asset_sizes_cm = torch.tensor(GATE_ASSET_GAP_SIZES_CM, dtype=torch.float32, device=self.device)

        if RANDOMIZE_GATE_SIZES_EACH_RESET:
            asset_to_slot = torch.stack(
                [torch.randperm(self.num_gates, device=self.device) for _ in range(n_envs)],
                dim=0,
            )
        else:
            asset_to_slot = torch.arange(self.num_gates, device=self.device).unsqueeze(0).repeat(n_envs, 1)

        slot_sizes_cm = torch.empty(n_envs, self.num_gates, dtype=torch.float32, device=self.device)
        slot_sizes_cm.scatter_(
            dim=1,
            index=asset_to_slot,
            src=asset_sizes_cm.unsqueeze(0).expand(n_envs, -1),
        )

        if ENABLE_GATE_HEIGHT_NOISE:
            gate_z_offset = (2.0 * torch.rand(n_envs, self.num_gates, device=self.device) - 1.0) * GATE_HEIGHT_NOISE_M
        else:
            gate_z_offset = torch.zeros(n_envs, self.num_gates, device=self.device)

        self.gate_sizes_cm[env_ids] = slot_sizes_cm
        self.gate_half_w[env_ids] = slot_sizes_cm / 200.0 - 0.01
        self.gate_half_h[env_ids] = slot_sizes_cm / 200.0 - 0.01

        # Gate quaternions, centers, and opening corners
        half_yaw = yaw_rads * 0.5
        gate_quats = torch.zeros(n_envs, self.num_gates, 4, device=self.device)
        gate_quats[:, :, 0] = torch.cos(half_yaw)
        gate_quats[:, :, 3] = torch.sin(half_yaw)

        for i, gs in enumerate(default_gates):
            gs[:, 3:7] = gate_quats[:, i]
            self.gate_centers[env_ids, i, :2] = gs[:, :2].clone()
            self.gate_centers[env_ids, i, 2] = (
                self.gate_half_h[env_ids, i] + GATE_OUTER_FRAME_HEIGHT_M + gate_z_offset[:, i]
            )

        # Final goal position
        for local_i, env_id in enumerate(env_ids):
            eid = int(env_id.item())
            rlen = int(self.route_lengths[eid].item())
            route_order = self.gate_order_per_env[eid, :rlen]
            last_g = int(route_order[rlen - 2].item())
            prev_g = int(route_order[rlen - 3].item()) if rlen >= 3 else last_g
            last_c = self.gate_centers[eid, last_g]
            if prev_g == last_g:
                gdir = torch.tensor([1.0, 0.0], device=self.device)
            else:
                gdir = last_c[:2] - self.gate_centers[eid, prev_g, :2]
                gdir = gdir / (torch.norm(gdir) + 1e-8)
            self.gate_centers[eid, self.final_goal_idx, :2] = last_c[:2] + 1.2 * gdir
            self.gate_centers[eid, self.final_goal_idx, 2] = 1.0

        # XY corners from centers + yaw
        for i in range(self.num_gates):
            self._write_gate_corners_rotated(
                env_ids,
                i,
                yaw_rads[:, i],
                self.gate_half_w[env_ids, i],
                mirrored=False,
            )

        # Z coordinates for corners
        for i in range(self.num_gates):
            h = self.gate_half_h[env_ids, i]
            c = self.gate_centers[env_ids, i, 2]
            self.gate_corners[env_ids, i, 0, 2] = c - h
            self.gate_corners[env_ids, i, 1, 2] = c - h
            self.gate_corners[env_ids, i, 2, 2] = c + h
            self.gate_corners[env_ids, i, 3, 2] = c + h
        self.gate_corners[env_ids, self.final_goal_idx] = 0.0

        # Route normals
        for env_id in env_ids:
            eid = int(env_id.item())
            rlen = int(self.route_lengths[eid].item())
            self._build_route_normals_for_env(eid, self.gate_order_per_env[eid, :rlen], rlen)

        # Initial desired position and robot pose
        first = self.gate_order_per_env[env_ids, 0]
        self._desired_pos_w[env_ids] = self.gate_centers[env_ids, first]
        self._hold_pos_w[env_ids] = self._desired_pos_w[env_ids].clone()

        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel[env_ids].clone()
        robot_pose = self._robot.data.default_root_state.clone()

        # Spawn farther back so the first approach is not a near-gate collision.
        # First gate is near x≈−3.0 → spawn x in [−6.0, −5.2] ≈ 2.2–3.0 m standoff.
        samples = torch.rand(n_envs, 4, device=self.device)
        mins = torch.tensor([-6.0, -0.8, 0.95, -12.0], device=self.device)
        maxs = torch.tensor([-5.2, 0.8, 1.40, 12.0], device=self.device)
        place = mins + samples * (maxs - mins)

        robot_pose[env_ids, :3] = place[:, :3] + self._terrain.env_origins[env_ids]
        hy = place[:, 3] * math.pi / 180.0 * 0.5
        q = torch.zeros(n_envs, 4, device=self.device)
        q[:, 0] = torch.cos(hy)
        q[:, 3] = torch.sin(hy)
        robot_pose[env_ids, 3:7] = q
        self._previous_advice_features[env_ids] = 0.0

        self._collision[env_ids] = False
        self._prev_agent_pos[env_ids] = robot_pose[env_ids, :3].clone()
        self._prev_progress_potential[env_ids] = 0.0
        self._prev_alignment_potential[env_ids] = 0.0
        self._fars_prev_pos[env_ids] = robot_pose[env_ids, :3].clone()
        self._fars_prev_dist_phi[env_ids] = -torch.linalg.norm(
            self._desired_pos_w[env_ids] - robot_pose[env_ids, :3], dim=1
        )
        if hasattr(self, "_fars_prev_align_phi"):
            # Reset alignment potential to current geometry at the new pose.
            self._fars_prev_align_phi[env_ids] = 0.0

        # Write initial robot and gate states back to the simulator
        gate_objects = [
            self.gate_01,
            self.gate_02,
            self.gate_03,
            self.gate_04,
            self.gate_05,
        ]

        for asset_idx, gate_obj in enumerate(gate_objects):
            slot_idx = asset_to_slot[:, asset_idx]
            pose = torch.stack(
                [default_gates[int(slot_idx[local_i].item())][local_i, :7] for local_i in range(n_envs)],
                dim=0,
            )
            pose[:, 2] += gate_z_offset[torch.arange(n_envs, device=self.device), slot_idx]
            gate_obj.write_root_pose_to_sim(pose, env_ids)

        self._robot.write_root_pose_to_sim(robot_pose[env_ids, :7], env_ids)
        self._robot.write_root_velocity_to_sim(robot_pose[env_ids, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _log_metric(self, name: str, value: float | None) -> None:
        """Always write `name` into extras['log'] (rl_games needs identical keys every batch)."""
        if value is None:
            value = self._metric_last.get(name, 0.0)
        else:
            self._metric_last[name] = value
        self.extras["log"][name] = value

    # ==================================================================================
    # Gate progress / pass
    # ==================================================================================

    def _get_gate_half_widths(self) -> torch.Tensor:
        """Opening half-width for each physical route slot: [num_envs, num_gates]."""
        return self.gate_half_w

    def _get_gate_half_heights(self) -> torch.Tensor:
        """Opening half-height for each physical route slot: [num_envs, num_gates]."""
        return self.gate_half_h

    def _update_gate_progress(self):
        agent_pos_w = self._robot.data.root_state_w[:, :3]
        mask = ~self._just_reset

        if mask.any():
            mask_env_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            old = self._active_gate_idx[mask].clone()

            active_entity = self.gate_order_per_env[mask_env_ids, self._active_gate_idx[mask]]

            self._progress_env_ids = mask_env_ids
            cand = self.update_active_gate_tolerance(
                prev_pos=self._prev_agent_pos[mask],
                curr_pos=agent_pos_w[mask],
                gate_centers=self.gate_centers[mask],
                gate_corners=self.gate_corners[mask],
                active_entity_idx=active_entity,
                active_gate_idx=self._active_gate_idx[mask],
                route_lengths=self.route_lengths[mask],
                cross_slack=GATE_PASS_CROSS_SLACK_M,
                opening_margin=GATE_PASS_OPENING_MARGIN_M,
                gate_depth=0.20,
            )

            if IS_SQUEEZE and REQUIRE_FIT_FOR_GATE_PROGRESS:
                fit_margin, _, _ = self._compute_current_fit_margin()
                reaches_goal = cand >= (self.route_lengths[mask] - 1)
                fit_ok = (fit_margin[mask] >= 0.0) | reaches_goal
                ok = (cand > old) & fit_ok
                new_active = torch.where(ok, cand, old)
            else:
                new_active = cand

            self._active_gate_idx[mask] = new_active
            # (the squeeze hold index is advanced in _get_rewards)

        self._prev_agent_pos[:] = agent_pos_w.clone()
        self._just_reset[:] = False
        self._set_nav_desired_pos_w()

    def _write_gate_corners_rotated(
        self,
        env_ids: torch.Tensor,
        gate_idx: int,
        yaw: torch.Tensor,
        half_width: torch.Tensor | float,
        mirrored: bool = False,
    ) -> None:
        center = self.gate_centers[env_ids, gate_idx]
        s = -1.0 if mirrored else 1.0

        wx = -torch.sin(yaw) * half_width * s
        wy = torch.cos(yaw) * half_width * s

        self.gate_corners[env_ids, gate_idx, 0, 0] = center[:, 0] - wx
        self.gate_corners[env_ids, gate_idx, 0, 1] = center[:, 1] - wy
        self.gate_corners[env_ids, gate_idx, 1, 0] = center[:, 0] + wx
        self.gate_corners[env_ids, gate_idx, 1, 1] = center[:, 1] + wy
        self.gate_corners[env_ids, gate_idx, 2, 0] = center[:, 0] + wx
        self.gate_corners[env_ids, gate_idx, 2, 1] = center[:, 1] + wy
        self.gate_corners[env_ids, gate_idx, 3, 0] = center[:, 0] - wx
        self.gate_corners[env_ids, gate_idx, 3, 1] = center[:, 1] - wy

    def update_active_gate_tolerance(
        self,
        prev_pos: torch.Tensor,
        curr_pos: torch.Tensor,
        gate_centers: torch.Tensor,
        gate_corners: torch.Tensor,
        active_entity_idx: torch.Tensor,
        active_gate_idx: torch.Tensor,
        route_lengths: torch.Tensor,
        cross_slack: float = 0.0,
        opening_margin: float = 0.10,
        gate_depth: float = 0.20,
    ) -> torch.Tensor:
        """
        Count pass if trajectory crosses directed plane entry->exit
        and intersection is inside the opening.

        NOTE: a front/back "tunnel" check (using gate_depth to also validate
        the entry/exit faces, not just this mid-plane) was tried here but
        reverted: it shares the same failure mode as the fit-required-progress
        flag above — it's tied to the one physics step where the mid-plane
        crossing fires, that crossing condition can't re-trigger once passed,
        and a single-step linear extrapolation across the gate's full depth
        (~0.4m) from a ~6cm per-step displacement is too unreliable to gate
        progress on without a permanent-stall risk. If real tunnel-thickness
        collision safety is needed, that belongs in the physical collision
        shape / COLLISION_REWARD, not this route-progress heuristic.
        """
        n = curr_pos.shape[0]
        ids = torch.arange(n, device=self.device)
        is_final = active_entity_idx >= self.num_gates
        pidx = torch.clamp(active_entity_idx, max=self.num_gates - 1)

        gate_center = gate_centers[ids, pidx]
        corners = gate_corners[ids, pidx]
        width_vec = corners[:, 1] - corners[:, 0]
        height_vec = corners[:, 3] - corners[:, 0]
        gw = torch.linalg.norm(width_vec, dim=-1).clamp_min(1e-6)
        gh = torch.linalg.norm(height_vec, dim=-1).clamp_min(1e-6)
        width_axis = width_vec / gw.unsqueeze(-1)
        height_axis = height_vec / gh.unsqueeze(-1)

        gids = self._progress_env_ids
        ridx = active_gate_idx.clamp(max=self.max_route_len - 1)
        gate_normal = self.route_normals_w[gids, ridx]
        nlen = torch.linalg.norm(gate_normal, dim=-1, keepdim=True).clamp_min(1e-8)

        phys = torch.cross(width_axis, height_axis, dim=-1)
        phys = phys / torch.linalg.norm(phys, dim=-1, keepdim=True).clamp_min(1e-6)
        gate_normal = torch.where(nlen > 1e-4, gate_normal / nlen, phys)

        plane_c = gate_center + GATE_PASS_NORMAL_OFFSET_M * gate_normal
        prev_s = torch.sum((prev_pos - plane_c) * gate_normal, dim=-1)
        curr_s = torch.sum((curr_pos - plane_c) * gate_normal, dim=-1)

        crossed = (prev_s < -cross_slack) & (curr_s >= cross_slack)
        crossed = crossed & (torch.norm(curr_pos - prev_pos, dim=-1) > 1e-4)

        denom = curr_s - prev_s
        t = torch.where(denom.abs() > 1e-6, -prev_s / denom, torch.full_like(denom, 0.5))
        t_clamped = t.clamp(0.0, 1.0)
        t_valid = (t >= -0.05) & (t <= 1.05)

        cross_pos = prev_pos + t_clamped.unsqueeze(-1) * (curr_pos - prev_pos)
        rel = cross_pos - gate_center
        inside = (torch.abs(torch.sum(rel * width_axis, dim=-1)) <= 0.5 * gw + opening_margin) & (
            torch.abs(torch.sum(rel * height_axis, dim=-1)) <= 0.5 * gh + opening_margin
        )

        valid = (~is_final) & crossed & t_valid & inside
        return torch.minimum(active_gate_idx + valid.long(), route_lengths - 1)

    # ==================================================================================
    # Fit / squeeze / fuzzy-feature helpers
    # ==================================================================================

    def _advice_features(
        self,
        distance_to_goal: torch.Tensor,
        fit_margin: torch.Tensor,
        squeeze_amount: torch.Tensor,
        is_final_goal: torch.Tensor,
    ) -> torch.Tensor:
        d = torch.clamp(distance_to_goal, 0.0, 5.0) / 5.0
        fm = torch.clamp(fit_margin, -0.30, 0.30) / 0.30
        return torch.stack([d, fm, squeeze_amount, is_final_goal], dim=-1)

    def _advice_vf_shaping_step(
        self,
        distance_to_goal: torch.Tensor,
        fit_margin: torch.Tensor,
        squeeze_amount: torch.Tensor,
        is_final_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Dynamic (PB) Value-Function advice [Harutyunyan et al., AAAI 2015]."""
        with torch.inference_mode(False), torch.enable_grad():
            feats_curr = self._advice_features(distance_to_goal, fit_margin, squeeze_amount, is_final_goal)
            prev_feats = self._previous_advice_features

            r_dagger = ADVICE_REWARD_C * (fit_margin >= 0.0).float()
            r_phi = -r_dagger

            phi_prev_old = self._advice_vf(prev_feats)

            with torch.no_grad():
                phi_curr_old = self._advice_vf(feats_curr)

            td_target = (r_phi + ADVICE_VF_GAMMA * phi_curr_old).detach()
            td_error = td_target - phi_prev_old
            loss = td_error.pow(2).mean()

            self._advice_vf_optim.zero_grad()
            loss.backward()
            self._advice_vf_optim.step()

            with torch.no_grad():
                phi_curr_new = self._advice_vf(feats_curr)

            shaping_reward = REWARD_GAMMA * phi_curr_new - phi_prev_old.detach()

            self._previous_advice_features = feats_curr.detach().clone()
            td_loss_log = td_error.detach().pow(2)

        self._episode_sums["advice_vf_td_loss"] += td_loss_log
        return shaping_reward.detach()

    def _get_squeeze_state(self):
        if not IS_SQUEEZE:
            z = torch.zeros(self.num_envs, device=self.device)
            return z, z
        max_angle = math.radians(45.0)
        actual_angle = self._robot.data.joint_pos[:, 0]
        a = torch.clamp(actual_angle / max_angle, -1.0, 1.0)
        return torch.clamp(torch.relu(-a), 0.0, 1.0), a

    def _traversal_state(self, slot: torch.Tensor) -> dict:
        """Geometry features of the drone vs. the gate at route slot `slot` (per env).

        clearance : per-side margin (m) of the CURRENT body envelope inside the opening,
                    centred on the body (lateral offset is handled by the alignment term,
                    since folding cannot fix it). Positive = fits. +0.15 for non-gates.
        urgency   : 0..1, how soon the body reaches the gate (ETA to entry); 1 while the
                    body overlaps the gate depth, 0 after it has exited or if moving away.
        Approximate link-centre envelope, NOT exact collision-mesh clearance.
        """
        ids = torch.arange(self.num_envs, device=self.device)
        slot = slot.clamp(max=self.max_route_len - 1)
        entity = self.gate_order_per_env[ids, slot]
        is_gate = entity < self.num_gates
        g = entity.clamp(max=self.num_gates - 1)

        corners = self.gate_corners[ids, g]
        center = self.gate_centers[ids, g]
        w = corners[:, 1] - corners[:, 0]
        h = corners[:, 3] - corners[:, 0]
        gw = torch.linalg.norm(w, dim=1).clamp_min(1e-6)
        gh = torch.linalg.norm(h, dim=1).clamp_min(1e-6)
        wa, ha = w / gw[:, None], h / gh[:, None]
        normal = self.route_normals_w[ids, slot]
        normal = normal / torch.linalg.norm(normal, dim=1, keepdim=True).clamp_min(1e-6)

        body = self._get_robot_body_positions_w()[:, self._fit_body_ids]
        rel = body - center[:, None, :]
        y = (rel * wa[:, None, :]).sum(-1)
        z = (rel * ha[:, None, :]).sum(-1)
        n = (rel * normal[:, None, :]).sum(-1)

        pad = DRONE_BODY_RADIUS_PADDING_M
        span_y = y.max(1).values - y.min(1).values + 2.0 * pad
        span_z = z.max(1).values - z.min(1).values + 2.0 * pad
        clearance = 0.5 * torch.minimum(gw - span_y, gh - span_z) - self._flrs_clearance_safety_m
        clearance = torch.where(is_gate, clearance, torch.full_like(clearance, 0.15))

        front = n.max(1).values + pad
        rear = n.min(1).values - pad
        half_depth = self._flrs_gate_half_depth_m
        entry_distance = (-half_depth - front).clamp_min(0.0)
        closing = (self._robot.data.root_lin_vel_w * normal).sum(1)
        eta = entry_distance / closing.clamp_min(0.05)
        urgency = torch.clamp(1.0 - eta / (2.0 * self._flrs_fold_response_s), 0.0, 1.0)
        urgency = torch.where(closing > 0.05, urgency, torch.zeros_like(urgency))
        overlaps = (front >= -half_depth) & (rear <= half_depth)
        urgency = torch.where(overlaps, torch.ones_like(urgency), urgency)
        # Folding only matters if the body is heading INTO the opening: fade urgency out when
        # the body centre is beside / above / below it (e.g. flying past the gate).
        y_c = y.mean(1).abs()
        z_c = z.mean(1).abs()
        off_opening = torch.maximum(y_c - 0.5 * gw, z_c - 0.5 * gh)
        near_opening = torch.clamp(1.0 - off_opening / 0.4, 0.0, 1.0)
        urgency = urgency * near_opening
        exited = rear > half_depth
        urgency = torch.where(exited | ~is_gate, torch.zeros_like(urgency), urgency)

        return {
            "is_gate": is_gate,
            "clearance": clearance,
            "urgency": urgency,
            "overlaps": overlaps,
            "exited": exited,
            "span_y": span_y,
            "gate_cm": self.gate_sizes_cm[ids, g],
        }

    def _required_fold(self, st: dict, squeeze_amount: torch.Tensor) -> torch.Tensor:
        """Fold in [0, 1] at which clearance would just reach 0 (linearised in the fold).

        Per-side clearance changes by FOLD_WIDTH_RANGE_M / 2 per unit fold. Using the measured
        clearance at the current fold keeps this self-correcting: it moves toward the minimal
        sufficient fold from either side. A small safety offset biases toward slightly more
        fold than the theoretical minimum (helps real mesh vs. envelope discrepancy).
        """
        half_range = 0.5 * FOLD_WIDTH_RANGE_M
        safety = 0.02 / half_range  # ~2 cm extra fold preference
        req = squeeze_amount - st["clearance"] / half_range + safety
        req = torch.clamp(req, 0.0, 1.0)
        return torch.where(st["is_gate"], req, torch.zeros_like(req))

    def _get_active_gate_width_axis_and_width(self):
        env_ids = torch.arange(self.num_envs, device=self.device)
        pidx = torch.clamp(self._get_current_entity_indices(), max=self.num_gates - 1)
        c = self.gate_corners[env_ids, pidx]
        w = c[:, 1] - c[:, 0]
        gw = torch.linalg.norm(w, dim=-1)
        return w / (gw.unsqueeze(-1) + 1e-8), gw

    def _get_robot_body_positions_w(self):
        if hasattr(self._robot.data, "body_pos_w"):
            return self._robot.data.body_pos_w
        if hasattr(self._robot.data, "body_state_w"):
            return self._robot.data.body_state_w[..., :3]
        raise AttributeError("body_pos_w / body_state_w missing")

    def _compute_fit_margin_for_route_slot(self, route_slot):
        """Shared width/height envelope fit, not an exact mesh-clearance test."""
        ids = torch.arange(self.num_envs, device=self.device)
        slot = route_slot.clamp(0, self.max_route_len - 1)
        entity = self.gate_order_per_env[ids, slot]
        pidx = entity.clamp(max=self.num_gates - 1)
        corners = self.gate_corners[ids, pidx]
        w = corners[:, 1] - corners[:, 0]
        h = corners[:, 3] - corners[:, 0]
        gw = torch.linalg.norm(w, dim=-1).clamp_min(1e-6)
        gh = torch.linalg.norm(h, dim=-1).clamp_min(1e-6)
        bp = self._get_robot_body_positions_w()[:, self._fit_body_ids]
        y = (bp * (w / gw.unsqueeze(-1)).unsqueeze(1)).sum(-1)
        z = (bp * (h / gh.unsqueeze(-1)).unsqueeze(1)).sum(-1)
        width = y.max(1).values - y.min(1).values + 2.0 * DRONE_BODY_RADIUS_PADDING_M
        height = z.max(1).values - z.min(1).values + 2.0 * DRONE_BODY_RADIUS_PADDING_M
        margin = torch.minimum(gw - width, gh - height) - GATE_CLEARANCE_MARGIN_M
        margin = torch.where(entity < self.num_gates, margin, torch.ones_like(margin))
        return margin, width, gw

    def _compute_current_fit_margin(self):
        axis, gw = self._get_active_gate_width_axis_and_width()
        bp = self._get_robot_body_positions_w()[:, self._fit_body_ids]
        proj = torch.sum(bp * axis.unsqueeze(1), dim=-1)
        span = proj.max(1).values - proj.min(1).values
        width = span + 2.0 * DRONE_BODY_RADIUS_PADDING_M
        return gw - width - GATE_CLEARANCE_MARGIN_M, width, gw

    def _get_closing_speed_to_goal(self, vec_unit):
        if hasattr(self._robot.data, "root_lin_vel_w"):
            v = self._robot.data.root_lin_vel_w
        else:
            v = quat_apply(self._robot.data.root_quat_w, self._robot.data.root_lin_vel_b)
        return torch.clamp(torch.sum(v * vec_unit, dim=-1), -3.0, 3.0)

    def get_relative_positions_to_active_gate(self, agent_pos_w, agent_rot_w, gate_corners, active_gate_idx):
        n = agent_pos_w.shape[0]
        env_ids = torch.arange(n, device=self.device)
        entity = self.gate_order_per_env[env_ids, active_gate_idx]
        pidx = torch.clamp(entity, max=self.num_gates - 1)
        corners = gate_corners[env_ids, pidx].clone()

        # Flip L/R on reverse visits so relative geometry encodes direction.
        sign = self.route_dir_signs[env_ids, active_gate_idx.clamp(max=self.max_route_len - 1)]

        reverse = sign < 0.0
        if reverse.any():
            c = corners[reverse]
            corners[reverse] = torch.stack([c[:, 1], c[:, 0], c[:, 3], c[:, 2]], dim=1)

        is_goal = entity >= self.num_gates

        corners_flat = corners.reshape(n * 4, 3)
        rel, _ = subtract_frame_transforms(
            agent_pos_w.repeat_interleave(4, 0),
            agent_rot_w.repeat_interleave(4, 0),
            corners_flat,
        )

        rel = rel.reshape(n, 4, 3)
        rel[is_goal] = 0.0
        return rel

    def _compute_gate_alignment_features(self, pos_w, agent_rot_w):
        env_ids = torch.arange(self.num_envs, device=self.device)
        pidx = torch.clamp(self._get_current_entity_indices(), max=self.num_gates - 1)
        corners = self.gate_corners[env_ids, pidx]
        center = self._desired_pos_w

        w = corners[:, 1] - corners[:, 0]
        h = corners[:, 3] - corners[:, 0]
        gw = torch.linalg.norm(w, dim=-1).clamp_min(1e-6)
        gh = torch.linalg.norm(h, dim=-1).clamp_min(1e-6)
        wa = w / gw.unsqueeze(-1)
        ha = h / gh.unsqueeze(-1)

        ridx = self._active_gate_idx.clamp(max=self.max_route_len - 1)
        rn = self.route_normals_w[env_ids, ridx]
        rn = rn / torch.linalg.norm(rn, dim=-1, keepdim=True).clamp_min(1e-6)
        to_g = center - pos_w
        to_g = to_g / torch.linalg.norm(to_g, dim=-1, keepdim=True).clamp_min(1e-6)
        approach = torch.clamp(torch.sum(rn * to_g, dim=-1), 0.0, 1.0)

        rel = pos_w - center
        lat = torch.abs(torch.sum(rel * wa, dim=-1)) / (0.5 * gw)
        ver = torch.abs(torch.sum(rel * ha, dim=-1)) / (0.5 * gh)
        cerr = torch.clamp(torch.sqrt(lat.square() + ver.square()), 0.0, 3.0)
        center_q = torch.exp(-1.0 * cerr.square())
        alignment_quality = torch.clamp(approach * center_q, 0.0, 1.0)

        # Heading-alignment: body forward axis vs. the route normal.
        fwd_b = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(pos_w.shape[0], -1)
        fwd_w = quat_apply(agent_rot_w, fwd_b)
        heading_align = torch.clamp(torch.sum(fwd_w * rn, dim=-1), 0.0, 1.0)

        return approach, cerr, alignment_quality, rn, heading_align

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                cfg = CUBOID_MARKER_CFG.copy()
                cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(cfg)
            self.goal_pos_visualizer.set_visibility(True)
        elif hasattr(self, "goal_pos_visualizer"):
            self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        self.goal_pos_visualizer.visualize(self._desired_pos_w)
