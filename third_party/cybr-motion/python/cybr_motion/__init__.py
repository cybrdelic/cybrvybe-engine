"""
CYBR MOTION — 100% Strict CC0 1.0 76-Muscle Full-Gravity Active Ragdoll & Zero-Root-Force RL Motion Engine.

Public Python API:
    - `CommercialActiveRagdoll`: Direct 500 Hz Full-Gravity Jacobian VMC controller (Phase 1 strict CC0)
    - `ZeroRootCC0Controller`: Pure-NumPy `0.0 N / 0.0 Nm` Zero-Root-Force RL locomotion (Phase 2 strict CC0)
    - `CommercialBlendSpace`: 100% Strict CC0 1.0 Quaternius/KinemIQ BlendSpace & Parkour/Combat library
    - `HumanoidAnatomyEnv`: 19-body, 39-DOF, 76-Hill-muscle MuJoCo musculoskeletal rig
    - `BODY_NAMES_19`, `JOINT_NAMES`, `RagdollShmPacket`
"""

from .controller import CommercialActiveRagdoll, CommercialBlendSpace
from .env import HumanoidAnatomyEnv, quat_to_rotmat
from .motion_priors import JOINT_NAMES
from .weapons import WeaponCommand, WeaponController, WeaponStance, load_weapon_spec, make_weapon_xml_injector
from .worker import BODY_NAMES_19, RagdollShmPacket, build_motion_env, reset_character, sync_world_proxies
from .zero_root_policy import PureNumpyZeroRootActor, ZERO_ROOT_POLICY_NPZ, ZeroRootCC0Controller

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BODY_NAMES_19",
    "JOINT_NAMES",
    "RagdollShmPacket",
    "CommercialBlendSpace",
    "CommercialActiveRagdoll",
    "ZeroRootCC0Controller",
    "PureNumpyZeroRootActor",
    "ZERO_ROOT_POLICY_NPZ",
    "HumanoidAnatomyEnv",
    "quat_to_rotmat",
    "WeaponStance",
    "WeaponCommand",
    "WeaponController",
    "load_weapon_spec",
    "make_weapon_xml_injector",
    "build_motion_env",
    "reset_character",
    "sync_world_proxies",
]
