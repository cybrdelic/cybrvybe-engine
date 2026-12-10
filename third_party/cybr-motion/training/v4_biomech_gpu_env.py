"""
CYBR MOTION V4 — First-Principles Biomechanical Zero-Root (`0.0 N / 0.0 Nm`) Athletic & Parkour GPU Env.

100% ZERO MOCAP. 100% ZERO SINE-WAVE / PROCEDURAL-IK PUPPETRY.
Learns authentic human locomotion & parkour purely from first-principles mechanics:
  1. Direct Neutral-Centered Compliant Action Space (NO `q_ref` in control or observations!):
     - Ballistic low-viscosity swing limbs + passive Achilles & plantar-windlass tendon springs
     - 30-40ms physiological muscle activation filter
     - Strictly ZERO pelvis root forces (`xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0]` ALWAYS!)
  2. Exact Bilateral Mirror Symmetry (`mirror_obs_v4`, `mirror_act_v4`):
     - Every observation, command, terrain scan, and skill mode (LOCO, JUMP, DUCK) is 100% left<->right symmetric
     - Enables exact mirror-symmetry PPO loss to mathematically eliminate limping, hitching & arm mismatch!
  3. True Human Mechanical Objectives (How Real Humans Move):
     - Whole-Body 3D Angular Momentum Cancellation (`L_fwd, L_lat, L_yaw -> 0`) -> drives natural opposite-arm pump
     - True Metabolic Cost of Transport (CoT) + Cubic Muscle Fatigue (`|tau/tau_max|^3`) -> passive ballistic swing
     - Narrow Inline Foot-Placement Corridor + Straight Knee Alignment -> kills bow-legged waddle everywhere
     - Contact-Synced Spinal CPG Alternating Rhythm (ZERO prescribed joint angles!) -> clean gait & flight phase
     - Vestibular Head Stabilization + Newtonian Acceleration Lean & Centripetal Curve Banking
     - 7-Point Predictive Forward Terrain Heightmap + 3-Point Overhead Ceiling Vision -> deliberate stair/hurdle footwork!
"""

import math
import os
import sys
import numpy as np
import mujoco
import torch
import warp as wp
import mujoco_warp as mjw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
PY_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.motion_priors import JOINT_NAMES
from build_v4_biomech_xml import OUT_V4_XML, build_v4_biomech_xml, get_v4_biomech_joint_params
from procedural_ik_prior import eval_procedural_pose_gpu

ACT_DIM = 39
# 1 (rz) + 3 (up) + 3 (v) + 3 (w) + 39 (q) + 39 (qd) + 15 (5 key bodies) + 2 (foot contacts)
# + 39 (act_filt) + 9 (cmd+CPG) + 14 (terrain+ceil vision) + 6 (skill) = 173
V4_OBS_DIM = 173

JUMP_DUR_STEPS = 54   # 1.08 s @ 50 Hz (14f crouch+push + 28f Newtonian 1.34m flight + 12f controlled landing absorb!)
DUCK_DUR_STEPS = 52   # 1.04 s @ 50 Hz (generous 0.69s low-duck window -> ~2.0m clearance corridor under 0.50m beam!)
SOLE_OFF = 0.072      # exact distance from l_foot/r_foot origin to bottom of col_heel/col_midfoot!

KEY_BODIES = ("head", "l_hand", "r_hand", "l_foot", "r_foot")
FWD_SCAN_DISTS = (0.20, 0.45, 0.75, 1.10, 1.50, 1.95, 2.45)
CEIL_SCAN_DISTS = (0.30, 1.00, 1.80)


def _smoothstep(a: float, b: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quat_to_rot_cols_gpu(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fwd = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)], dim=-1)
    up = torch.stack([2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    return fwd, up


def wrap_pi_gpu(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def froude_cadence_gpu(v_mag: torch.Tensor) -> torch.Tensor:
    """Natural human Froude-scaled bipedal stride frequency (Hz): idle=0, walk~0.95, jog~1.30, sprint~1.62."""
    v = torch.clamp(v_mag, 0.0, 5.0)
    c_walk = 0.74 + 0.21 * v
    c_run = 0.88 + 0.18 * v
    w_run = _smoothstep(1.45, 2.35, v)
    cad = (1.0 - w_run) * c_walk + w_run * c_run
    return torch.where(v < 0.06, torch.zeros_like(v), cad)


# =============================================================================
# EXACT BILATERAL LEFT <-> RIGHT MIRROR OPERATORS (Verified Involutions!)
# =============================================================================
def _build_joint39_mirror_perm_sign() -> tuple[list[int], list[float]]:
    """
    Exact 39-DOF bilateral mirror for `humanoid_anatomy.xml`:
      - Centerline [0..10]: flip roll & yaw signs {1, 2, 4, 5, 7, 8, 10}; keep pitch {0, 3, 6, 9}
      - Left Arm [11..17] <-> Right Arm [18..24]: pure swap (+1, right axes are already mirrored in XML!)
      - Left Leg [25..31] <-> Right Leg [32..38]: pure swap (+1, right axes are already mirrored in XML!)
    """
    perm = list(range(39))
    sign = [1.0] * 39
    for idx in (1, 2, 4, 5, 7, 8, 10):
        sign[idx] = -1.0
    for k in range(7):
        perm[11 + k] = 18 + k
        perm[18 + k] = 11 + k
        perm[25 + k] = 32 + k
        perm[32 + k] = 25 + k
    return perm, sign


def build_v4_mirror_maps(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(obs_perm, obs_sign, act_perm, act_sign)` on `device`."""
    j_perm, j_sign = _build_joint39_mirror_perm_sign()

    obs_perm = list(range(V4_OBS_DIM))
    obs_sign = [1.0] * V4_OBS_DIM

    # [0] rz_rel: +1
    # [1..3] up_fwd (+1), up_lat (-1), up_z (+1)
    obs_sign[2] = -1.0
    # [4..6] v_fwd (+1), v_lat (-1), vz (+1)
    obs_sign[5] = -1.0
    # [7..9] wx_roll (-1), wy_pitch (+1), wz_yaw (-1)
    obs_sign[7] = -1.0
    obs_sign[9] = -1.0

    # [10..48] q_norm (39)
    for j in range(39):
        obs_perm[10 + j] = 10 + j_perm[j]
        obs_sign[10 + j] = j_sign[j]
    # [49..87] qd_scaled (39)
    for j in range(39):
        obs_perm[49 + j] = 49 + j_perm[j]
        obs_sign[49 + j] = j_sign[j]

    # [88..102] 5 key bodies: head(88..90), l_hand(91..93), r_hand(94..96), l_foot(97..99), r_foot(100..102)
    obs_sign[89] = -1.0  # head dy
    for k in range(3):
        obs_perm[91 + k] = 94 + k
        obs_perm[94 + k] = 91 + k
        obs_perm[97 + k] = 100 + k
        obs_perm[100 + k] = 97 + k
    obs_sign[92] = -1.0
    obs_sign[95] = -1.0
    obs_sign[98] = -1.0
    obs_sign[101] = -1.0

    # [103..104] foot contacts: l_contact <-> r_contact
    obs_perm[103] = 104
    obs_perm[104] = 103

    # [105..143] act_filt (39)
    for j in range(39):
        obs_perm[105 + j] = 105 + j_perm[j]
        obs_sign[105 + j] = j_sign[j]

    # [144..152] cmd_vx (+1), cmd_vy (-1), cmd_wz (-1), cos(dyaw) (+1), sin(dyaw) (-1),
    #            bank (-1), sin(2pi*ph) (-1), cos(2pi*ph) (-1), cmd_ax (+1)
    for idx in (145, 146, 148, 149, 150, 151):
        obs_sign[idx] = -1.0

    # [153..166] zL <-> zR; rest (+7 fwd heights, slope, 3 ceil, obs_h) all +1
    obs_perm[153] = 154
    obs_perm[154] = 153

    # [167..172] skill mode & progress: all +1

    return (
        torch.tensor(obs_perm, device=device, dtype=torch.long),
        torch.tensor(obs_sign, device=device, dtype=torch.float32),
        torch.tensor(j_perm, device=device, dtype=torch.long),
        torch.tensor(j_sign, device=device, dtype=torch.float32),
    )


def mirror_obs_v4(obs: torch.Tensor, obs_perm: torch.Tensor, obs_sign: torch.Tensor) -> torch.Tensor:
    return obs[..., obs_perm] * obs_sign


def mirror_act_v4(act: torch.Tensor, act_perm: torch.Tensor, act_sign: torch.Tensor) -> torch.Tensor:
    return act[..., act_perm] * act_sign


# =============================================================================
# CLOSED-FORM GPU ARENA TERRAIN & CEILING QUERIES (Batched Vectorized, Ultra-Fast!)
# =============================================================================
def _eval_stairs_z_gpu(x: torch.Tensor) -> torch.Tensor:
    up_idx = torch.floor((x - 1.83) / 0.34) + 1.0
    dn_idx = 5.0 - torch.floor((x - 6.27) / 0.36)
    z_st = torch.where((x >= 1.83) & (x < 3.53), 0.17 * torch.clamp(up_idx, 1.0, 5.0), torch.zeros_like(x))
    z_st = torch.where((x >= 3.53) & (x < 6.27), torch.full_like(x, 1.02), z_st)
    z_st = torch.where((x >= 6.27) & (x < 8.07), 0.17 * torch.clamp(dn_idx, 1.0, 5.0), z_st)
    return z_st


def eval_world_height_v4_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    in_st = (y >= 36.0) & (y <= 60.0)
    in_pk = (y >= -60.0) & (y <= -36.0)
    z_st = _eval_stairs_z_gpu(x)
    z_ramp = torch.clamp((x - 18.0) / 5.20, 0.0, 1.0) * 0.92
    z_pk = torch.where((x >= 18.0) & (x < 23.2), z_ramp, torch.zeros_like(x))
    z_pk = torch.where((x >= 23.2) & (x <= 27.6), torch.full_like(x, 0.92), z_pk)
    z_pk = torch.where((x >= 3.85) & (x <= 4.15), torch.full_like(x, 0.50), z_pk)
    z_pk = torch.where((x >= 14.05) & (x <= 14.95), torch.full_like(x, 0.78), z_pk)
    return torch.where(in_st, z_st, torch.where(in_pk, z_pk, torch.zeros_like(x)))


def eval_support_ground_v4_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    in_st = (y >= 36.0) & (y <= 60.0)
    in_pk = (y >= -60.0) & (y <= -36.0)
    z_st = _eval_stairs_z_gpu(x)
    z_ramp = torch.clamp((x - 18.0) / 5.20, 0.0, 1.0) * 0.92
    z_pk = torch.where((x >= 18.0) & (x < 23.2), z_ramp, torch.zeros_like(x))
    z_pk = torch.where((x >= 23.2) & (x <= 27.6), torch.full_like(x, 0.92), z_pk)
    return torch.where(in_st, z_st, torch.where(in_pk, z_pk, torch.zeros_like(x)))


def eval_ceiling_clearance_v4_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    in_portal = (y >= -60.0) & (y <= -36.0) & (x >= 8.70) & (x <= 9.30)
    return torch.where(in_portal, torch.full_like(x, 1.34), torch.full_like(x, 2.50))


@wp.kernel
def _lerp_ctrl_v4_kernel(
    q_prev: wp.array2d(dtype=float),
    q_new: wp.array2d(dtype=float),
    w: float,
    ctrl_out: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    ctrl_out[i, j] = q_prev[i, j] + w * (q_new[i, j] - q_prev[i, j])


class V4BiomechZeroRootGPUEnv:
    """100% First-Principles Biomechanical Zero-Mocap, Zero-q_ref, Zero-Root (0.0 N / 0.0 Nm) GPU Env."""

    def __init__(
        self,
        n_envs: int = 2048,
        device: str = "cuda",
        eval_mode: bool = False,
        max_steps: int = 340,
    ):
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.max_steps = int(max_steps)

        wp.init()
        wp.set_device("cuda:0")

        build_v4_biomech_xml(OUT_V4_XML)
        self.mj_model = mujoco.MjModel.from_xml_path(OUT_V4_XML)

        self.m = mjw.put_model(self.mj_model)
        if hasattr(self.m.opt, "warn_overflow"):
            self.m.opt.warn_overflow = 0
        self.d = mjw.make_data(self.mj_model, nworld=self.n_envs, nconmax=128, njmax=400)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.xpos = wp.to_torch(self.d.xpos)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.act_force = wp.to_torch(self.d.actuator_force)

        self.q_tgt_prev_wp = wp.zeros((self.n_envs, ACT_DIM), dtype=float, device="cuda:0")
        self.q_tgt_new_wp = wp.zeros((self.n_envs, ACT_DIM), dtype=float, device="cuda:0")
        self.q_tgt_prev = wp.to_torch(self.q_tgt_prev_wp)
        self.q_tgt_new = wp.to_torch(self.q_tgt_new_wp)

        params = get_v4_biomech_joint_params()
        self.q_neutral = torch.tensor(params["q_neutral"], device=self.device, dtype=torch.float32)
        self.act_scale = torch.tensor(params["act_scale"], device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(params["alpha_vec"], device=self.device, dtype=torch.float32)

        jnt_ids = np.array([mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES], dtype=np.int32)
        j_rng = self.mj_model.jnt_range[jnt_ids]
        self.jnt_min = torch.tensor(j_rng[:, 0], device=self.device, dtype=torch.float32)
        self.jnt_max = torch.tensor(j_rng[:, 1], device=self.device, dtype=torch.float32)
        c_rng = self.mj_model.actuator_ctrlrange
        self.ctrl_min = torch.tensor(c_rng[:, 0], device=self.device, dtype=torch.float32)
        self.ctrl_max = torch.tensor(c_rng[:, 1], device=self.device, dtype=torch.float32)
        self.jnt_mid = 0.5 * (self.jnt_min + self.jnt_max)
        self.jnt_half = torch.clamp(0.5 * (self.jnt_max - self.jnt_min), min=0.1)

        f_rng = self.mj_model.actuator_forcerange
        gear_arr = 0.5 * (np.abs(f_rng[:, 0]) + np.abs(f_rng[:, 1]))
        self.gear_t = torch.tensor(np.maximum(gear_arr, 15.0), device=self.device, dtype=torch.float32)

        # Body masses & IDs for EXACT 3D Whole-Body Angular Momentum (Herr & Popovic 2008)!
        body_mass = np.asarray(self.mj_model.body_mass, dtype=np.float32)
        self.body_mass_t = torch.tensor(body_mass, device=self.device, dtype=torch.float32)  # [nbody]
        self.total_mass = float(body_mass.sum())

        self.thorax_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.l_hand_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
        self.r_hand_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.l_shin_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_shin")
        self.r_shin_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_shin")
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.l_toes_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_toes")
        self.r_toes_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_toes")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in KEY_BODIES],
            device=self.device,
            dtype=torch.long,
        )

        # Env state buffers
        self.step_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_ax = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_wz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.target_yaw = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.turn_rate = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.strength_scale = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)

        # Role: 0=flat_loco, 1=flat_jump, 2=flat_duck, 3=parkour_strip, 4=stair_strip
        self.env_role = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.spawn_y_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        # Human Developmental Motor Curriculum [0.0 = walk/jog -> 0.5 = sprint/jump/duck -> 1.0 = full parkour + stairs!]
        self.curriculum_level = 1.0 if self.eval_mode else 0.0
        # Decaying Newborn Spinal Stepping Reflex (1.0 early exploration scaffold -> anneals all the way to 0.00 pure mechanics!)
        self.reflex_weight = 0.0 if self.eval_mode else 1.0

        # Skill state machine: 0=LOCO, 1=JUMP, 2=DUCK
        self.skill_mode = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_step = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_dur = torch.full((self.n_envs,), JUMP_DUR_STEPS, device=self.device, dtype=torch.long)
        self.skill_cd = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.post_duck_grace = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.post_jump_grace = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.duck_cleared_low = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.jump_cleared_high = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev2_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_force = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_qd = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_xpos = torch.zeros((self.n_envs, self.mj_model.nbody, 3), device=self.device, dtype=torch.float32)
        self.prev_vz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.prev_l_on = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)
        self.prev_r_on = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)

        self.push_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.push_cd = torch.randint(60, 150, (self.n_envs,), device=self.device, dtype=torch.long)
        self.push_vec = torch.zeros((self.n_envs, 3), device=self.device, dtype=torch.float32)

        self.obs_buf = torch.zeros((self.n_envs, V4_OBS_DIM), device=self.device, dtype=torch.float32)
        self._act_in = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self._rew_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self._done_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        # Live biomechanical diagnostics (logged during training!)
        self.diag_jump_peak_rz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_jump_peak_ft = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.jump_hurdle_tier = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.diag_duck_min_hd = torch.full((self.n_envs,), 2.0, device=self.device, dtype=torch.float32)
        self.diag_duck_hdx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_lat_sep = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_lyaw_abs = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_arm_opp = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_fspan = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.fwd_dists_t = torch.tensor(FWD_SCAN_DISTS, device=self.device, dtype=torch.float32).view(1, -1)
        self.ceil_dists_t = torch.tensor((0.0,) + CEIL_SCAN_DISTS, device=self.device, dtype=torch.float32).view(1, -1)

        # Capture 4 separate 200 Hz Warp physics CUDA graphs + fast kinematics graph (WDDM TDR safe!)
        self.kin_graph = None
        self.reset_all()
        mjw.kinematics(self.m, self.d)
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as kcap:
            mjw.kinematics(self.m, self.d)
        self.kin_graph = kcap.graph
        self.step_graphs = []
        for k in range(1, 5):
            with wp.ScopedCapture() as cap:
                wp.launch(
                    _lerp_ctrl_v4_kernel,
                    dim=(self.n_envs, ACT_DIM),
                    inputs=[self.q_tgt_prev_wp, self.q_tgt_new_wp, float(0.25 * k), self.d.ctrl],
                )
                mjw.step(self.m, self.d)
            self.step_graphs.append(cap.graph)
        self.reset_all()

    def _sense_world_v4_gpu(self, ppos: torch.Tensor, cy: torch.Tensor, sy: torch.Tensor):
        """Batched 7-point forward terrain scan + foot terrain + 3-point overhead ceiling vision (3 total GPU calls!)."""
        px, py = ppos[:, 0], ppos[:, 1]
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]

        # Single batched [N, 5] support-ground query: [pelvis, l_foot, r_foot, back(-0.35), ahead(+0.55)]
        sup_x = torch.stack([px, lf_p[:, 0], rf_p[:, 0], px - 0.35 * cy, px + 0.55 * cy], dim=-1)
        sup_y = torch.stack([py, lf_p[:, 1], rf_p[:, 1], py - 0.35 * sy, py + 0.55 * sy], dim=-1)
        sup_z = eval_support_ground_v4_gpu(sup_x, sup_y)
        z_p, z_l, z_r, z_back, z_sup_ahead = sup_z[:, 0], sup_z[:, 1], sup_z[:, 2], sup_z[:, 3], sup_z[:, 4]

        is_jump = self.skill_mode == 1
        z_base = torch.where(is_jump, torch.minimum(z_p, torch.minimum(z_l, z_r)), torch.maximum(z_p, 0.5 * (z_l + z_r)))

        # Single batched [N, 7] forward world-height scan
        fwd_x = px.unsqueeze(-1) + cy.unsqueeze(-1) * self.fwd_dists_t
        fwd_y = py.unsqueeze(-1) + sy.unsqueeze(-1) * self.fwd_dists_t
        fwd_z = eval_world_height_v4_gpu(fwd_x, fwd_y)
        fwd_rel = fwd_z - z_base.unsqueeze(-1)
        fwd_scan = torch.clamp(fwd_rel, -0.8, 1.2)
        obs_h = torch.clamp(torch.max(fwd_rel[:, 0:5], dim=-1).values, 0.0, 1.5)

        raw_slope = torch.clamp((z_sup_ahead - z_back) / 0.90, -0.42, 0.42)
        slope = torch.where(torch.abs(z_sup_ahead - z_p) > 0.34, torch.zeros_like(raw_slope), raw_slope)

        # Single batched [N, 4] ceiling scan: [0.0, +0.30, +1.00, +1.80]
        cx = px.unsqueeze(-1) + cy.unsqueeze(-1) * self.ceil_dists_t
        cy_q = py.unsqueeze(-1) + sy.unsqueeze(-1) * self.ceil_dists_t
        cc = eval_ceiling_clearance_v4_gpu(cx, cy_q)
        ceil_now = cc[:, 0]
        ceil_scan = cc[:, 1:4] / 2.50
        return z_base, z_l, z_r, fwd_scan, slope, ceil_scan, ceil_now, obs_h

    def _compute_obs(self, sense_cache=None) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        fwd_w, up_w = quat_to_rot_cols_gpu(pquat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        if sense_cache is None:
            z_base, z_l, z_r, fwd_scan, slope, ceil_scan, _, obs_h = self._sense_world_v4_gpu(ppos, cy, sy)
        else:
            z_base, z_l, z_r, fwd_scan, slope, ceil_scan, _, obs_h = sense_cache
        rz_rel = (ppos[:, 2] - z_base).unsqueeze(-1)

        up_loc = torch.stack([cy * up_w[:, 0] + sy * up_w[:, 1], -sy * up_w[:, 0] + cy * up_w[:, 1], up_w[:, 2]], dim=-1)
        v_loc = torch.stack([cy * self.qvel[:, 0] + sy * self.qvel[:, 1], -sy * self.qvel[:, 0] + cy * self.qvel[:, 1], self.qvel[:, 2]], dim=-1)
        w_loc = torch.stack([cy * self.qvel[:, 3] + sy * self.qvel[:, 4], -sy * self.qvel[:, 3] + cy * self.qvel[:, 4], self.qvel[:, 5]], dim=-1)

        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]
        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_sc = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        kb_pos = self.xpos[:, self.key_bid_t, :]  # [N, 5, 3]
        dx = kb_pos[:, :, 0] - ppos[:, 0:1]
        dy = kb_pos[:, :, 1] - ppos[:, 1:2]
        dz = kb_pos[:, :, 2] - z_base.unsqueeze(-1)
        kb_loc = torch.stack([cy.unsqueeze(-1) * dx + sy.unsqueeze(-1) * dy, -sy.unsqueeze(-1) * dx + cy.unsqueeze(-1) * dy, dz], dim=-1).reshape(self.n_envs, 15)

        lf_clr = (self.xpos[:, self.l_foot_bid, 2] - z_l) - SOLE_OFF
        rf_clr = (self.xpos[:, self.r_foot_bid, 2] - z_r) - SOLE_OFF
        l_cont = torch.sigmoid((0.025 - lf_clr) / 0.010)
        r_cont = torch.sigmoid((0.025 - rf_clr) / 0.010)
        cont_obs = torch.stack([l_cont, r_cont], dim=-1)

        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        bank_tgt = torch.clamp(-self.cmd_vx * self.cmd_wz / 9.81, -0.30, 0.30)
        cmd_obs = torch.stack([
            self.cmd_vx / 4.0,
            self.cmd_vy / 1.5,
            self.cmd_wz / 2.0,
            torch.cos(dyaw),
            torch.sin(dyaw),
            bank_tgt,
            torch.sin(2.0 * math.pi * self.phase),
            torch.cos(2.0 * math.pi * self.phase),
            torch.clamp(self.cmd_ax / 5.0, -1.0, 1.0),
        ], dim=-1)

        terr_obs = torch.cat([
            torch.clamp(z_l - z_base, -0.6, 0.6).unsqueeze(-1),
            torch.clamp(z_r - z_base, -0.6, 0.6).unsqueeze(-1),
            fwd_scan,
            slope.unsqueeze(-1),
            ceil_scan,
            (obs_h / 1.5).unsqueeze(-1),
        ], dim=-1)

        skill_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        skill_obs = torch.stack([
            (self.skill_mode == 0).float(),
            (self.skill_mode == 1).float(),
            (self.skill_mode == 2).float(),
            skill_u,
            torch.sin(math.pi * skill_u),
            torch.cos(math.pi * skill_u),
        ], dim=-1)

        obs = torch.cat([rz_rel, up_loc, v_loc, w_loc, q_norm, qd_sc, kb_loc, cont_obs, self.act_filt, cmd_obs, terr_obs, skill_obs], dim=-1)
        return torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def _reset_masked(self, mask: torch.Tensor):
        if not bool(mask.any().item()):
            return
        n = self.n_envs
        dev = self.device
        m_f = mask.float()
        m_q = mask.unsqueeze(-1)

        # Developmental Motor Curriculum (Human learning order: walk/jog -> sprint/curves -> jumps/ducks -> physical parkour & stairs!)
        curr = float(self.curriculum_level)
        r_u = torch.rand(n, device=dev)
        if curr < 0.25:
            # Stage 1: 100% flat locomotion (walk -> jog -> gentle curves) so bipedal balance locks in fast!
            new_role = torch.zeros(n, device=dev, dtype=torch.long)
        elif curr < 0.60:
            # Stage 2: 65% flat omni/sprint/curves + 20% jumps + 15% ducks
            new_role = torch.where(r_u < 0.65, torch.zeros(n, device=dev, dtype=torch.long),
                       torch.where(r_u < 0.85, torch.full((n,), 1, device=dev, dtype=torch.long),
                                               torch.full((n,), 2, device=dev, dtype=torch.long)))
        else:
            # Stage 3 (Full): 42% flat omni/sprint/curves/shoves, 20% jumps, 12% ducks, 15% physical parkour strip, 11% physical stairs!
            new_role = torch.where(r_u < 0.36, torch.zeros(n, device=dev, dtype=torch.long),
                       torch.where(r_u < 0.54, torch.full((n,), 1, device=dev, dtype=torch.long),
                       torch.where(r_u < 0.82, torch.full((n,), 2, device=dev, dtype=torch.long),
                       torch.where(r_u < 0.91, torch.full((n,), 3, device=dev, dtype=torch.long),
                                               torch.full((n,), 4, device=dev, dtype=torch.long)))))
        self.env_role.copy_(torch.where(mask, new_role, self.env_role))

        max_spd = 2.40 + 2.00 * min(curr / 0.65, 1.0)
        max_tr = 0.85 + 0.65 * min(curr / 0.65, 1.0)
        u_spd = torch.rand(n, device=dev)
        vx_flat = torch.where(u_spd < 0.10, torch.zeros_like(u_spd),
                  torch.where(u_spd < 0.28, 0.85 + torch.rand(n, device=dev) * 0.90,
                  torch.where(u_spd < 0.54, 1.70 + torch.rand(n, device=dev) * 1.05,
                  torch.where(u_spd < 0.92, 2.70 + torch.rand(n, device=dev) * 1.35,
                  torch.where(u_spd < 0.96, -(0.65 + torch.rand(n, device=dev) * 0.50), torch.zeros_like(u_spd))))))
        vx_flat = torch.clamp(vx_flat, -1.15, max_spd)
        vy_flat = torch.where(u_spd >= 0.96,
                              torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0) * (0.70 + torch.rand(n, device=dev) * 0.50),
                              torch.zeros_like(u_spd))
        tr_flat = torch.where(torch.rand(n, device=dev) < 0.55, (torch.rand(n, device=dev) * 2.0 - 1.0) * max_tr, torch.zeros_like(u_spd))

        u_jv = torch.rand(n, device=dev)
        vx_jump = torch.where(u_jv < 0.30, torch.rand(n, device=dev) * 1.05,
                  torch.where(u_jv < 0.65, 1.05 + torch.rand(n, device=dev) * 1.45,
                                           2.50 + torch.rand(n, device=dev) * 1.35))
        vx_duck = 2.15 + torch.rand(n, device=dev) * 1.95
        vx_pk = 3.15 + torch.rand(n, device=dev) * 0.95
        vx_st = 0.90 + torch.rand(n, device=dev) * 0.95

        new_vx = torch.where(new_role == 0, vx_flat,
                 torch.where(new_role == 1, vx_jump,
                 torch.where(new_role == 2, vx_duck,
                 torch.where(new_role == 3, vx_pk, vx_st))))
        new_vy = torch.where(new_role == 0, vy_flat, torch.zeros_like(vy_flat))
        new_tr = torch.where(new_role == 0, tr_flat, torch.zeros_like(tr_flat))
        if self.eval_mode:
            new_role.zero_()
            self.env_role.copy_(torch.where(mask, new_role, self.env_role))
            new_vx = torch.full((n,), 3.4, device=dev)
            new_vy = torch.zeros_like(new_vx)
            new_tr = torch.zeros_like(new_vx)

        # Spawn locations (flat worlds are isolated in MuJoCo Warp -> spawn cleanly at origin 0,0!)
        sx_flat = torch.zeros(n, device=dev)
        sy_flat = torch.zeros(n, device=dev)
        yaw_flat = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi

        u_pk = torch.rand(n, device=dev)
        sx_pk = torch.where(u_pk < 0.25, -1.2 + torch.rand(n, device=dev) * 1.4,
                torch.where(u_pk < 0.50, 4.4 + torch.rand(n, device=dev) * 1.4,
                torch.where(u_pk < 0.72, 9.6 + torch.rand(n, device=dev) * 1.4,
                torch.where(u_pk < 0.86, 15.2 + torch.rand(n, device=dev) * 1.6,
                                         22.2 + torch.rand(n, device=dev) * 1.5))))
        sy_pk = -48.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 9.0

        u_st = torch.rand(n, device=dev)
        sx_st = torch.where(u_st < 0.65, -0.4 + torch.rand(n, device=dev) * 1.2, 4.0 + torch.rand(n, device=dev) * 1.1)
        sy_st = 48.0 + (torch.rand(n, device=dev) * 2.0 - 1.0) * 9.0

        sx = torch.where(new_role == 3, sx_pk, torch.where(new_role == 4, sx_st, sx_flat))
        sy_pos = torch.where(new_role == 3, sy_pk, torch.where(new_role == 4, sy_st, sy_flat))
        new_yaw = torch.where((new_role == 3) | (new_role == 4), (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.06, yaw_flat)
        z_ground = eval_world_height_v4_gpu(sx, sy_pos)

        new_ph = torch.rand(n, device=dev)
        cy, sy = torch.cos(new_yaw), torch.sin(new_yaw)

        # Clean static neutral standing pose + subtle phase-matched split-stance start (mirror-exact, ZERO q_ref!)
        q0 = self.q_neutral.unsqueeze(0).expand(n, -1).clone()
        sp_split = torch.clamp(new_vx / 2.5, 0.0, 1.0) * torch.cos(2.0 * math.pi * new_ph)
        q0[:, 25] = q0[:, 25] - 0.22 * sp_split   # L hip fwd when cos > 0
        q0[:, 32] = q0[:, 32] + 0.22 * sp_split   # R hip back when cos > 0 (exact mirror!)
        q0[:, 28] = q0[:, 28] + 0.16 * torch.abs(sp_split)
        q0[:, 35] = q0[:, 35] + 0.16 * torch.abs(sp_split)
        q0[:, 11] = q0[:, 11] + 0.28 * sp_split   # L arm back when L leg fwd
        q0[:, 18] = q0[:, 18] - 0.28 * sp_split   # R arm fwd when L leg fwd (exact mirror!)
        if not self.eval_mode:
            q0 = torch.clamp(q0 + torch.randn_like(q0) * 0.03, self.jnt_min, self.jnt_max)

        new_qpos = torch.zeros_like(self.qpos)
        new_qpos[:, 0] = sx
        new_qpos[:, 1] = sy_pos
        new_qpos[:, 2] = z_ground + 0.938
        new_qpos[:, 3] = torch.cos(0.5 * new_yaw)
        new_qpos[:, 6] = torch.sin(0.5 * new_yaw)
        new_qpos[:, 7:46] = q0

        # Start inside stable support velocity envelope so runner accelerates smoothly 0 -> 4.4 m/s without step-1 faceplant!
        sp_vx = torch.clamp(new_vx * 0.25, -0.4, 0.95)
        sp_vy = torch.clamp(new_vy * 0.25, -0.35, 0.35)
        new_qvel = torch.zeros_like(self.qvel)
        new_qvel[:, 0] = (cy * sp_vx - sy * sp_vy) * 0.80
        new_qvel[:, 1] = (sy * sp_vx + cy * sp_vy) * 0.80

        self.qpos.copy_(torch.where(m_q, new_qpos, self.qpos))
        self.qvel.copy_(torch.where(m_q, new_qvel, self.qvel))
        self.ctrl.copy_(torch.where(m_q, q0, self.ctrl))
        self.q_tgt_prev.copy_(torch.where(m_q, q0, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m_q, q0, self.q_tgt_new))
        self.xfrc.mul_(1.0 - m_f.view(n, 1, 1))

        self.step_buf.copy_(torch.where(mask, torch.zeros_like(self.step_buf), self.step_buf))
        self.phase.copy_(torch.where(mask, new_ph, self.phase))
        self.cmd_vx.copy_(torch.where(mask, sp_vx, self.cmd_vx))
        self.cmd_vx_tgt.copy_(torch.where(mask, new_vx, self.cmd_vx_tgt))
        self.cmd_vy.copy_(torch.where(mask, sp_vy, self.cmd_vy))
        self.cmd_vy_tgt.copy_(torch.where(mask, new_vy, self.cmd_vy_tgt))
        self.cmd_ax.copy_(torch.where(mask, torch.zeros_like(self.cmd_ax), self.cmd_ax))
        self.cmd_wz.copy_(torch.where(mask, torch.zeros_like(self.cmd_wz), self.cmd_wz))
        self.target_yaw.copy_(torch.where(mask, new_yaw, self.target_yaw))
        self.turn_rate.copy_(torch.where(mask, new_tr, self.turn_rate))
        self.spawn_y_ref.copy_(torch.where(mask, sy_pos, self.spawn_y_ref))
        self.cmd_timer.copy_(torch.where(mask, torch.randint(55, 130, (n,), device=dev), self.cmd_timer))

        new_str = torch.ones(n, device=dev) if self.eval_mode else (0.92 + torch.rand(n, device=dev) * 0.16)
        self.strength_scale.copy_(torch.where(mask, new_str, self.strength_scale))

        self.skill_mode.copy_(torch.where(mask, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(mask, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_dur.copy_(torch.where(mask, torch.full_like(self.skill_dur, JUMP_DUR_STEPS), self.skill_dur))
        init_cd = torch.where((new_role == 1) | (new_role == 2), torch.randint(18, 44, (n,), device=dev), torch.randint(8, 20, (n,), device=dev))
        self.skill_cd.copy_(torch.where(mask, init_cd, self.skill_cd))
        self.post_duck_grace.copy_(torch.where(mask, torch.zeros_like(self.post_duck_grace), self.post_duck_grace))
        self.post_jump_grace.copy_(torch.where(mask, torch.zeros_like(self.post_jump_grace), self.post_jump_grace))
        self.duck_cleared_low.copy_(torch.where(mask, torch.zeros_like(self.duck_cleared_low), self.duck_cleared_low))
        self.jump_cleared_high.copy_(torch.where(mask, torch.zeros_like(self.jump_cleared_high), self.jump_cleared_high))

        self.act_filt.copy_(torch.where(m_q, torch.zeros_like(self.act_filt), self.act_filt))
        self.prev_act.copy_(torch.where(m_q, torch.zeros_like(self.prev_act), self.prev_act))
        self.prev2_act.copy_(torch.where(m_q, torch.zeros_like(self.prev2_act), self.prev2_act))
        self.prev_force.copy_(torch.where(m_q, torch.zeros_like(self.prev_force), self.prev_force))
        self.prev_qd.copy_(torch.where(m_q, torch.zeros_like(self.prev_qd), self.prev_qd))
        self.prev_vz.copy_(torch.where(mask, torch.zeros_like(self.prev_vz), self.prev_vz))
        self.prev_l_on.copy_(torch.where(mask, torch.ones_like(self.prev_l_on), self.prev_l_on))
        self.prev_r_on.copy_(torch.where(mask, torch.ones_like(self.prev_r_on), self.prev_r_on))
        self.push_timer.copy_(torch.where(mask, torch.zeros_like(self.push_timer), self.push_timer))
        self.push_cd.copy_(torch.where(mask, torch.randint(60, 150, (n,), device=dev), self.push_cd))

        self.diag_jump_peak_rz.copy_(torch.where(mask, torch.zeros_like(self.diag_jump_peak_rz), self.diag_jump_peak_rz))
        self.diag_jump_peak_ft.copy_(torch.where(mask, torch.zeros_like(self.diag_jump_peak_ft), self.diag_jump_peak_ft))
        self.jump_hurdle_tier.copy_(torch.where(mask, torch.zeros_like(self.jump_hurdle_tier), self.jump_hurdle_tier))
        self.diag_duck_min_hd.copy_(torch.where(mask, torch.full_like(self.diag_duck_min_hd, 2.0), self.diag_duck_min_hd))
        self.diag_duck_hdx.copy_(torch.where(mask, torch.zeros_like(self.diag_duck_hdx), self.diag_duck_hdx))

        if self.kin_graph is not None:
            wp.capture_launch(self.kin_graph)
        else:
            mjw.kinematics(self.m, self.d)
        self.prev_xpos.copy_(torch.where(mask.view(n, 1, 1), self.xpos, self.prev_xpos))

    def reset_all(self) -> torch.Tensor:
        self._reset_masked(torch.ones(self.n_envs, device=self.device, dtype=torch.bool))
        self.obs_buf.copy_(self._compute_obs())
        return self.obs_buf

    def _pre_physics(self):
        act = torch.clamp(self._act_in, -1.0, 1.0)
        ppos = self.qpos[:, 0:3]
        q_cur = self.qpos[:, 7:46]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        yaw_pre = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy_p, sy_p = torch.cos(yaw_pre), torch.sin(yaw_pre)
        z_base, z_l, z_r, _, _, _, _, _ = self._sense_world_v4_gpu(ppos, cy_p, sy_p)
        rz_rel_pre = ppos[:, 2] - z_base

        # 1. Dynamic Command Resampling (curriculum-scaled speed & curves!)
        curr_s = float(self.curriculum_level)
        max_spd_s = 2.40 + 2.00 * min(curr_s / 0.65, 1.0)
        max_tr_s = 0.85 + 0.65 * min(curr_s / 0.65, 1.0)
        self.cmd_timer.sub_(1)
        resamp = (self.cmd_timer <= 0) & (self.env_role == 0) & (self.skill_mode == 0)
        u = torch.rand(self.n_envs, device=self.device)
        nxt_vx = torch.where(u < 0.14, torch.zeros_like(u),
                 torch.where(u < 0.36, 0.85 + torch.rand(self.n_envs, device=self.device) * 0.90,
                 torch.where(u < 0.62, 1.65 + torch.rand(self.n_envs, device=self.device) * 1.15,
                 torch.where(u < 0.86, 2.70 + torch.rand(self.n_envs, device=self.device) * 1.70,
                 torch.where(u < 0.93, -(0.65 + torch.rand(self.n_envs, device=self.device) * 0.50), torch.zeros_like(u))))))
        nxt_vx = torch.clamp(nxt_vx, -1.15, max_spd_s)
        nxt_vy = torch.where(u >= 0.93,
                             torch.where(torch.rand(self.n_envs, device=self.device) < 0.5, 1.0, -1.0) * (0.70 + torch.rand(self.n_envs, device=self.device) * 0.50),
                             torch.zeros_like(u))
        nxt_tr = torch.where(torch.rand(self.n_envs, device=self.device) < 0.60,
                             (torch.rand(self.n_envs, device=self.device) * 2.0 - 1.0) * max_tr_s,
                             torch.zeros_like(u))
        self.cmd_vx_tgt.copy_(torch.where(resamp, nxt_vx, self.cmd_vx_tgt))
        self.cmd_vy_tgt.copy_(torch.where(resamp, nxt_vy, self.cmd_vy_tgt))
        self.turn_rate.copy_(torch.where(resamp, nxt_tr, self.turn_rate))
        self.cmd_timer.copy_(torch.where(resamp, torch.randint(55, 130, (self.n_envs,), device=self.device), self.cmd_timer))

        prev_vx = self.cmd_vx.clone()
        dvx = torch.clamp(self.cmd_vx_tgt - self.cmd_vx, -0.09, 0.076)
        self.cmd_vx.add_(torch.where(self.skill_mode == 0, dvx, torch.zeros_like(dvx)))
        dvy = torch.clamp(self.cmd_vy_tgt - self.cmd_vy, -0.07, 0.07)
        self.cmd_vy.add_(torch.where(self.skill_mode == 0, dvy, torch.zeros_like(dvy)))
        self.cmd_ax.copy_(torch.clamp((self.cmd_vx - prev_vx) / 0.02, -5.0, 5.0))

        tr_eff = torch.where(self.skill_mode == 0, self.turn_rate, torch.zeros_like(self.turn_rate))
        self.target_yaw.copy_(wrap_pi_gpu(self.target_yaw + tr_eff * 0.02))
        dyaw_pre = wrap_pi_gpu(self.target_yaw - yaw_pre)
        self.cmd_wz.copy_(torch.clamp(dyaw_pre * 2.2, -1.75, 1.75))

        # 2. Skill State Machine (0=LOCO, 1=JUMP, 2=DUCK)
        self.skill_cd.copy_(torch.clamp(self.skill_cd - 1, min=0))
        self.post_duck_grace.copy_(torch.clamp(self.post_duck_grace - 1, min=0))
        self.post_jump_grace.copy_(torch.clamp(self.post_jump_grace - 1, min=0))

        in_skill = self.skill_mode > 0
        self.skill_step.copy_(torch.where(in_skill, self.skill_step + 1, self.skill_step))
        skill_done = in_skill & (self.skill_step >= self.skill_dur)
        was_duck = skill_done & (self.skill_mode == 2)
        was_jump = skill_done & (self.skill_mode == 1)
        self.post_duck_grace.copy_(torch.where(was_duck, torch.full_like(self.post_duck_grace, 24), self.post_duck_grace))
        self.post_jump_grace.copy_(torch.where(was_jump, torch.full_like(self.post_jump_grace, 26), self.post_jump_grace))
        self.skill_mode.copy_(torch.where(skill_done, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(skill_done, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_cd.copy_(torch.where(skill_done, torch.randint(32, 65, (self.n_envs,), device=self.device), self.skill_cd))

        lf_clr_pre = (self.xpos[:, self.l_foot_bid, 2] - z_l) - SOLE_OFF
        rf_clr_pre = (self.xpos[:, self.r_foot_bid, 2] - z_r) - SOLE_OFF
        foot_planted_pre = torch.minimum(lf_clr_pre, rf_clr_pre) < 0.038
        can_trig = (self.skill_mode == 0) & (self.skill_cd == 0) & (rz_rel_pre > 0.72) & (up_w[:, 2] > 0.80) & foot_planted_pre
        pk_near_jump = (self.env_role == 3) & (((ppos[:, 0] >= 2.25) & (ppos[:, 0] <= 3.45)) | ((ppos[:, 0] >= 12.45) & (ppos[:, 0] <= 13.70)))
        trig_jump = can_trig & ((self.env_role == 1) | pk_near_jump) & (self.cmd_vx > 1.2)
        pk_near_duck = (self.env_role == 3) & (ppos[:, 0] >= 6.95) & (ppos[:, 0] <= 8.15)
        trig_duck = can_trig & (~trig_jump) & ((self.env_role == 2) | pk_near_duck) & (self.cmd_vx > 2.0)

        self.skill_mode.copy_(torch.where(trig_jump, torch.ones_like(self.skill_mode),
                              torch.where(trig_duck, torch.full_like(self.skill_mode, 2), self.skill_mode)))
        self.skill_step.copy_(torch.where(trig_jump | trig_duck, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_dur.copy_(torch.where(trig_jump, torch.full_like(self.skill_dur, JUMP_DUR_STEPS),
                             torch.where(trig_duck, torch.full_like(self.skill_dur, DUCK_DUR_STEPS), self.skill_dur)))
        self.duck_cleared_low.copy_(torch.where(trig_duck, torch.zeros_like(self.duck_cleared_low), self.duck_cleared_low))
        self.jump_cleared_high.copy_(torch.where(trig_jump, torch.zeros_like(self.jump_cleared_high), self.jump_cleared_high))
        self.diag_jump_peak_rz.copy_(torch.where(trig_jump, torch.zeros_like(self.diag_jump_peak_rz), self.diag_jump_peak_rz))
        self.diag_jump_peak_ft.copy_(torch.where(trig_jump, torch.zeros_like(self.diag_jump_peak_ft), self.diag_jump_peak_ft))
        u_tier = torch.rand(self.n_envs, device=self.device)
        new_tier = torch.where(u_tier < 0.40, torch.zeros_like(self.jump_hurdle_tier),
                   torch.where(u_tier < 0.70, torch.ones_like(self.jump_hurdle_tier),
                                              torch.full_like(self.jump_hurdle_tier, 2)))
        self.jump_hurdle_tier.copy_(torch.where(trig_jump, new_tier, self.jump_hurdle_tier))

        # 3. Contact-Coupled Spinal CPG Clock (Kuramoto heelstrike sync — adapts naturally to stairs & drops!)
        v_cmd_mag = torch.hypot(self.cmd_vx, self.cmd_vy)
        is_piv = (v_cmd_mag < 0.16) & (torch.abs(self.cmd_wz) > 0.28)
        cad = froude_cadence_gpu(torch.where(is_piv, torch.full_like(v_cmd_mag, 0.70), v_cmd_mag))
        ph_next = torch.remainder(self.phase + cad * 0.02, 1.0)

        # Gentle heelstrike phase synchronization during locomotion (true sole clearance < 2.8cm!)
        l_on_now = (lf_clr_pre < 0.028).float()
        r_on_now = (rf_clr_pre < 0.028).float()
        l_strike = (l_on_now > 0.5) & (self.prev_l_on < 0.5) & (self.skill_mode == 0) & (v_cmd_mag > 0.25)
        r_strike = (r_on_now > 0.5) & (self.prev_r_on < 0.5) & (self.skill_mode == 0) & (v_cmd_mag > 0.25)
        # Signed shortest phase error to 0.0 (left strike) or 0.5 (right strike)
        err_l = torch.remainder(0.0 - ph_next + 0.5, 1.0) - 0.5
        err_r = torch.remainder(0.5 - ph_next + 0.5, 1.0) - 0.5
        ph_next = torch.where(l_strike, torch.remainder(ph_next + 0.12 * err_l, 1.0), ph_next)
        ph_next = torch.where(r_strike, torch.remainder(ph_next + 0.12 * err_r, 1.0), ph_next)
        # On jump exit, align phase cleanly with whichever foot is planted lower!
        ph_land = torch.where(lf_clr_pre <= rf_clr_pre, torch.zeros_like(ph_next), torch.full_like(ph_next, 0.5))
        ph_next = torch.where(was_jump, ph_land, ph_next)
        self.phase.copy_(ph_next)
        self.prev_l_on.copy_(l_on_now)
        self.prev_r_on.copy_(r_on_now)

        # 4. Direct Neutral-Centered Muscle Activation Control (ZERO q_ref, ZERO sine waves, ZERO root forces!)
        self.act_filt.copy_(self.act_filt + self.alpha_vec * (act - self.act_filt))
        q_des = torch.clamp(self.q_neutral + self.act_scale * self.act_filt, self.ctrl_min, self.ctrl_max)
        q_eff = torch.clamp(q_cur + (q_des - q_cur) * self.strength_scale.unsqueeze(-1), self.ctrl_min, self.ctrl_max)
        self.q_tgt_new.copy_(q_eff)

        # Snapshot pre-step body positions for exact 3D whole-body angular momentum & foot-slip calculation
        self.prev_xpos.copy_(self.xpos)
        self.prev_vz.copy_(self.qvel[:, 2])

        # STRICT ZERO-ROOT-FORCE GUARANTEE: xfrc[:, pelvis, :] == 0 ALWAYS! Shoves unlock once Stage 2 balance is solid!
        self.xfrc.zero_()
        if not self.eval_mode and self.curriculum_level >= 0.45:
            self.push_cd.sub_(1)
            trig_p = (self.push_cd <= 0) & (self.skill_mode == 0) & (self.env_role == 0) & (torch.rand(self.n_envs, device=self.device) < 0.08) & (rz_rel_pre > 0.72)
            ang = torch.rand(self.n_envs, device=self.device) * (2.0 * math.pi)
            mag = 100.0 + torch.rand(self.n_envs, device=self.device) * 135.0
            new_pv = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), torch.full_like(mag, 12.0)], dim=-1)
            self.push_vec.copy_(torch.where(trig_p.unsqueeze(-1), new_pv, self.push_vec))
            self.push_timer.copy_(torch.where(trig_p, torch.full_like(self.push_timer, 3), self.push_timer))
            self.push_cd.copy_(torch.where(self.push_cd <= 0, torch.randint(75, 160, (self.n_envs,), device=self.device), self.push_cd))
            active_p = self.push_timer > 0
            self.xfrc[:, self.thorax_id, 0:3].copy_(torch.where(active_p.unsqueeze(-1), self.push_vec, self.xfrc[:, self.thorax_id, 0:3]))
            self.push_timer.copy_(torch.clamp(self.push_timer - 1, min=0))

    def _post_physics(self):
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)

        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        sense = self._sense_world_v4_gpu(ppos, cy, sy)
        z_base, z_l, z_r, fwd_scan, slope, _, ceil_now, _ = sense
        obs = self._compute_obs(sense)
        rz_rel = ppos[:, 2] - z_base

        ct, st = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_fwd_t = ct * self.qvel[:, 0] + st * self.qvel[:, 1]
        v_lat_t = -st * self.qvel[:, 0] + ct * self.qvel[:, 1]
        wz = self.qvel[:, 5]
        dyaw = wrap_pi_gpu(self.target_yaw - yaw)

        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]
        lt_p = self.xpos[:, self.l_toes_bid, :]
        rt_p = self.xpos[:, self.r_toes_bid, :]
        ls_p = self.xpos[:, self.l_shin_bid, :]
        rs_p = self.xpos[:, self.r_shin_bid, :]
        lh_p = self.xpos[:, self.l_hand_bid, :]
        rh_p = self.xpos[:, self.r_hand_bid, :]
        hd_p = self.xpos[:, self.head_id, :]

        head_z_rel = hd_p[:, 2] - z_base
        lf_clr = (lf_p[:, 2] - z_l) - SOLE_OFF
        rf_clr = (rf_p[:, 2] - z_r) - SOLE_OFF
        min_foot_z = torch.minimum(lf_clr, rf_clr)
        max_foot_z = torch.maximum(lf_clr, rf_clr)

        is_loco = self.skill_mode == 0
        is_jump = self.skill_mode == 1
        is_duck = self.skill_mode == 2
        in_d_grace = self.post_duck_grace > 0
        in_j_grace = self.post_jump_grace > 0
        skill_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        valid_sm = (self.step_buf > 2).float()

        v_cmd_mag = torch.hypot(self.cmd_vx, self.cmd_vy)
        v_fwd_cmd = torch.clamp(self.cmd_vx, min=0.0)
        move_w = _smoothstep(0.10, 0.40, v_cmd_mag)
        jog_w = _smoothstep(1.50, 2.50, v_fwd_cmd)
        sprint_w = _smoothstep(2.55, 3.85, v_fwd_cmd)
        strafe_w = torch.clamp(torch.abs(self.cmd_vy) / torch.clamp(v_cmd_mag, min=0.35), 0.0, 1.0) * move_w
        non_strafe = 1.0 - 0.80 * strafe_w

        # =====================================================================
        # 1. EXACT 3D WHOLE-BODY ANGULAR MOMENTUM (Herr & Popovic 2008!)
        #    Minimizing L_yaw forces opposite-arm sprinter pumping from physics!
        # =====================================================================
        v_bodies = torch.clamp((self.xpos - self.prev_xpos) / 0.02, -12.0, 12.0)  # [N, nbody, 3]
        mw = self.body_mass_t.view(1, -1, 1)  # [1, nbody, 1]
        r_com = torch.sum(mw * self.xpos, dim=1, keepdim=True) / self.total_mass
        v_com = torch.sum(mw * v_bodies, dim=1, keepdim=True) / self.total_mass
        L_world = torch.sum(mw * torch.cross(self.xpos - r_com, v_bodies - v_com, dim=-1), dim=1)  # [N, 3]
        L_fwd = cy * L_world[:, 0] + sy * L_world[:, 1]
        L_lat = -sy * L_world[:, 0] + cy * L_world[:, 1]
        L_yaw = L_world[:, 2]

        r_angmom = valid_sm * (
            1.45 * torch.exp(-0.42 * (L_yaw ** 2) - 0.10 * (L_fwd ** 2) - 0.07 * (L_lat ** 2))
            - 0.10 * torch.clamp(L_yaw ** 2, max=20.0)
            - 0.04 * torch.clamp(L_fwd ** 2 + L_lat ** 2, max=20.0)
        )

        # =====================================================================
        # 2. VESTIBULAR POSTURE, NEWTONIAN LEAN/BANK & HEAD STILLNESS
        # =====================================================================
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        up_lat = -sy * up_w[:, 0] + cy * up_w[:, 1]
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.12))
        pel_roll = torch.atan2(up_lat, torch.clamp(up_z, min=0.12))
        th_pitch = pel_pitch + q_j[:, 0] + q_j[:, 3]
        th_roll = pel_roll - q_j[:, 1] - q_j[:, 4]
        hd_pitch = th_pitch + q_j[:, 6] + q_j[:, 9]
        hd_roll = th_roll - q_j[:, 7]

        # Pure Newtonian acceleration lean + centripetal curve bank (zero mocap!)
        pitch_tgt = (
            0.03 + 0.036 * v_fwd_cmd + 0.032 * sprint_w
            + torch.clamp(0.042 * self.cmd_ax, -0.14, 0.15) * move_w
            + 0.34 * slope
        )
        roll_tgt = torch.clamp(-v_fwd_cmd * self.cmd_wz / 9.81, -0.24, 0.24)
        rz_tgt = 0.925 - 0.028 * jog_w - 0.012 * sprint_w - 0.018 * torch.clamp(-slope, min=0.0)

        # Upright tall athletic pelvis, thorax, spine & proud head height (KILLS BOTH backward limbo AND Naruto-hunch!)
        head_z_tgt = 1.54 - 0.030 * jog_w - 0.020 * sprint_w
        head_x_rel = cy * (hd_p[:, 0] - ppos[:, 0]) + sy * (hd_p[:, 1] - ppos[:, 1])
        head_x_tgt = 0.02 + 0.030 * v_fwd_cmd + 0.12 * slope
        r_poise_loco = is_loco.float() * (
            1.75 * torch.exp(-20.0 * (pel_pitch - pitch_tgt) ** 2 - 34.0 * (pel_roll - roll_tgt) ** 2)
            + 1.85 * torch.exp(-20.0 * (th_pitch - (pitch_tgt + 0.05 + 0.03 * jog_w)) ** 2 - 38.0 * (th_roll - roll_tgt) ** 2)
            + 1.60 * torch.exp(-22.0 * (rz_rel - rz_tgt) ** 2)
            + 2.40 * (~in_d_grace).float() * torch.exp(-28.0 * (head_z_rel - head_z_tgt) ** 2)
            + 1.60 * (~in_d_grace).float() * torch.exp(-32.0 * (head_x_rel - head_x_tgt) ** 2)
        )
        # UNGATED posture & ligament-stop guard (NEVER shrunk by vel_gate*stride_gate -> impossible to cheat CoT on spine stops!)
        spine_lim_lo = torch.clamp((self.jnt_min[0:6] + 0.07) - q_j[:, 0:6], min=0.0).sum(dim=-1)
        spine_lim_hi = torch.clamp(q_j[:, 0:6] - (self.jnt_max[0:6] - 0.07), min=0.0).sum(dim=-1)
        r_posture_pen = (is_loco & (~in_d_grace)).float() * (
            -16.0 * torch.clamp(1.42 - head_z_rel, min=0.0)
            - 14.0 * torch.clamp(0.84 - rz_rel, min=0.0)
            - 16.0 * torch.clamp(-0.02 - q_j[:, 0], min=0.0)   # kills backward lumbar limbo (-0.55 stop cheat!)
            - 14.0 * torch.clamp(-0.02 - q_j[:, 3], min=0.0)   # kills backward thorax arch!
            - 16.0 * torch.clamp(-0.02 - th_pitch, min=0.0)    # torso NEVER leans backward!
            - 12.0 * torch.clamp(-0.03 - head_x_rel, min=0.0)  # head NEVER trails behind pelvis!
            - 12.0 * torch.clamp(-0.08 - pel_pitch, min=0.0)   # pelvis never tilts backward!
            - 10.0 * torch.clamp(q_j[:, 0] - 0.24, min=0.0)    # kills forward lumbar hunch!
            - 14.0 * torch.clamp(q_j[:, 3] - 0.20, min=0.0)    # keeps upper chest proud (no rounded shoulders!)
            - 12.0 * torch.clamp(th_pitch - 0.34, min=0.0)     # kills forward Naruto hunch!
        ) - 18.0 * (spine_lim_lo + spine_lim_hi)
        r_gaze = 1.60 * torch.exp(-28.0 * (hd_pitch ** 2) - 38.0 * (hd_roll ** 2))
        r_head_dir = 1.85 * torch.exp(-7.5 * (dyaw ** 2))

        wx_loc = cy * self.qvel[:, 3] + sy * self.qvel[:, 4]
        wy_loc = -sy * self.qvel[:, 3] + cy * self.qvel[:, 4]
        loco_sober = (is_loco | (is_jump & (skill_u > 0.78))) & (~in_d_grace)
        r_vestibular = valid_sm * loco_sober.float() * (
            -0.65 * torch.clamp(wx_loc ** 2 + wy_loc ** 2, max=16.0)
            - 0.22 * torch.clamp(q_j[:, 1] ** 2 + q_j[:, 4] ** 2, max=0.25)  # no drunk side-bending lumbar/thorax!
            - 0.08 * torch.clamp(torch.mean(qd_j[:, 6:11] ** 2, dim=-1), max=25.0)  # calm head/neck
        )

        # =====================================================================
        # 3. NARROW INLINE FOOT CORRIDOR & STRAIGHT KNEE ALIGNMENT (KILLS WADDLE!)
        #    Applies on straight sprints, curves, stairs, AND low-duck!
        # =====================================================================
        lf_y_loc = -sy * (lf_p[:, 0] - ppos[:, 0]) + cy * (lf_p[:, 1] - ppos[:, 1])
        rf_y_loc = -sy * (rf_p[:, 0] - ppos[:, 0]) + cy * (rf_p[:, 1] - ppos[:, 1])
        lat_sep = lf_y_loc - rf_y_loc
        knee_sep = -sy * (ls_p[:, 0] - rs_p[:, 0]) + cy * (ls_p[:, 1] - rs_p[:, 1])

        # Per-foot physical non-clipping inline corridor (shoe half-width = 0.042m):
        # Left foot center in [+0.068, +0.105m], Right foot center in [-0.105, -0.068m] -> lat_sep in [0.135, 0.21m] at ALL speeds!
        l_cross = torch.clamp(0.068 - lf_y_loc, min=0.0)
        r_cross = torch.clamp(0.068 + rf_y_loc, min=0.0)
        l_wide = torch.clamp(lf_y_loc - 0.105, min=0.0)
        r_wide = torch.clamp(-rf_y_loc - 0.105, min=0.0)
        too_narrow = l_cross + r_cross
        too_wide = l_wide + r_wide
        knee_wide = torch.clamp(knee_sep - 0.220, min=0.0)
        hip_splay = torch.clamp(q_j[:, 26] - 0.13, min=0.0) ** 2 + torch.clamp(q_j[:, 33] - 0.13, min=0.0) ** 2
        hip_duck = torch.clamp(torch.abs(q_j[:, 27]) - 0.14, min=0.0) ** 2 + torch.clamp(torch.abs(q_j[:, 34]) - 0.14, min=0.0) ** 2
        # Foot pointing straight forward (toe Y matches foot Y in pelvis frame)
        l_toe_dy = -sy * (lt_p[:, 0] - lf_p[:, 0]) + cy * (lt_p[:, 1] - lf_p[:, 1])
        r_toe_dy = -sy * (rt_p[:, 0] - rf_p[:, 0]) + cy * (rt_p[:, 1] - rf_p[:, 1])
        foot_yaw_err = torch.clamp(torch.abs(l_toe_dy) - 0.025, min=0.0) ** 2 + torch.clamp(torch.abs(r_toe_dy) - 0.025, min=0.0) ** 2

        r_narrow = non_strafe * (
            2.10 * torch.exp(-40.0 * (too_narrow ** 2) - 36.0 * (too_wide ** 2) - 26.0 * (knee_wide ** 2))
        )
        r_narrow_pen = non_strafe * (
            -28.0 * too_narrow
            - 22.0 * too_wide
            - 10.0 * knee_wide
            - 5.0 * hip_splay
            - 3.0 * hip_duck
            - 18.0 * foot_yaw_err
        )

        # =====================================================================
        # 4. SPINAL CPG ALTERNATING BIPEDAL RHYTHM + RAIBERT FOOT PLACEMENT
        #    (ZERO joint-angle imitation; anti-sync kills kangaroo bunny-hopping!)
        # =====================================================================
        lf_x_loc = cy * (lf_p[:, 0] - ppos[:, 0]) + sy * (lf_p[:, 1] - ppos[:, 1])
        rf_x_loc = cy * (rf_p[:, 0] - ppos[:, 0]) + sy * (rf_p[:, 1] - ppos[:, 1])
        lh_x_loc = cy * (lh_p[:, 0] - ppos[:, 0]) + sy * (lh_p[:, 1] - ppos[:, 1])
        rh_x_loc = cy * (rh_p[:, 0] - ppos[:, 0]) + sy * (rh_p[:, 1] - ppos[:, 1])
        foot_span = lf_x_loc - rf_x_loc
        hand_span = rh_x_loc - lh_x_loc

        is_piv = (v_cmd_mag < 0.16) & (torch.abs(self.cmd_wz) > 0.28)
        gait_on = torch.clamp(move_w + 0.85 * is_piv.float(), 0.0, 1.0)
        duty = 0.60 - 0.20 * jog_w - 0.08 * sprint_w
        u_l = self.phase
        u_r = torch.remainder(self.phase + 0.5, 1.0)
        l_stance_des = (u_l < duty).float()
        r_stance_des = (u_r < duty).float()
        l_st_u = torch.clamp(u_l / torch.clamp(duty, min=0.20), 0.0, 1.0)
        r_st_u = torch.clamp(u_r / torch.clamp(duty, min=0.20), 0.0, 1.0)
        l_sw_u = torch.clamp((u_l - duty) / torch.clamp(1.0 - duty, min=0.20), 0.0, 1.0)
        r_sw_u = torch.clamp((u_r - duty) / torch.clamp(1.0 - duty, min=0.20), 0.0, 1.0)

        # Smooth true shoe-sole contact indicator [0..1] (0.92 flat on ground, 0.03 at 6cm lift!)
        l_on = torch.sigmoid((0.025 - lf_clr) / 0.010)
        r_on = torch.sigmoid((0.025 - rf_clr) / 0.010)

        # Look ahead for upcoming stair step riser -> automatic high-knee step clearance!
        step_ahead = torch.clamp(torch.maximum(fwd_scan[:, 0], fwd_scan[:, 1]), 0.0, 0.36)
        clr_peak = 0.085 * gait_on + 0.155 * jog_w + 0.125 * sprint_w + 0.90 * step_ahead
        l_clr_tgt = clr_peak * torch.sin(math.pi * l_sw_u)
        r_clr_tgt = clr_peak * torch.sin(math.pi * r_sw_u)

        # Raibert capture-point foot placement (Raibert 1986) + Anti-Phase Stride Span (kills kangaroo bunny-hopping!)
        x_cap = torch.clamp(0.145 * self.cmd_vx + 0.075 * torch.sign(self.cmd_vx) * move_w, -0.24, 0.44) * non_strafe
        l_x_tgt = torch.where(u_l < duty, (1.0 - 2.0 * l_st_u) * x_cap, (-1.0 + 2.0 * l_sw_u) * x_cap)
        r_x_tgt = torch.where(u_r < duty, (1.0 - 2.0 * r_st_u) * x_cap, (-1.0 + 2.0 * r_sw_u) * x_cap)
        span_tgt = l_x_tgt - r_x_tgt  # oscillates cleanly +/- 0.50m (walk) .. +/- 0.85m (sprint), 100% mirror-exact!

        # Anti-bunny-hop penalty (LINEAR, never squaring-vanished!): kills double-foot kangaroo hopping cold!
        span_abs_err = torch.abs(foot_span - span_tgt)
        hop_sync_pen = move_w * non_strafe * (
            -4.20 * span_abs_err
            - 3.80 * (1.0 - l_on) * (1.0 - r_on) * torch.exp(-20.0 * (foot_span ** 2))
            - 2.60 * torch.clamp(torch.abs(span_tgt) - torch.abs(foot_span), min=0.0)
        )
        r_raibert = move_w * non_strafe * (
            3.20 * torch.exp(-6.5 * (foot_span - span_tgt) ** 2)
            + 1.60 * (0.5 * torch.exp(-10.0 * (lf_x_loc - l_x_tgt) ** 2) + 0.5 * torch.exp(-10.0 * (rf_x_loc - r_x_tgt) ** 2))
        ) + hop_sync_pen

        # Stance wants solid sole contact; swing wants clean sole lift (penalize gluing swing foot!)
        l_cpg = l_stance_des * l_on + (1.0 - l_stance_des) * (
            (1.0 - l_on) * (0.45 + 0.55 * torch.exp(-18.0 * torch.clamp(l_clr_tgt - lf_clr, min=0.0) ** 2))
            - 0.85 * l_on
        )
        r_cpg = r_stance_des * r_on + (1.0 - r_stance_des) * (
            (1.0 - r_on) * (0.45 + 0.55 * torch.exp(-18.0 * torch.clamp(r_clr_tgt - rf_clr, min=0.0) ** 2))
            - 0.85 * r_on
        )
        r_idle_feet = (1.0 - gait_on) * (0.5 * (l_on + r_on))
        r_cpg = is_loco.float() * (~in_j_grace).float() * (3.00 * (gait_on * 0.5 * (l_cpg + r_cpg) + r_idle_feet) + r_raibert)

        # =====================================================================
        # 5. NATURAL ATHLETIC ARM MECHANICS (ZERO SINE-WAVE — PURE OPPOSITION + INERTIA!)
        # =====================================================================
        # Opposite-arm / leg rotational opposition: lock hand_span DIRECTLY to real physical foot_span (zero clock-lag desync!)
        # 100% Left<->Right mirror-invariant: BOTH hand_span and foot_span flip sign (-1)!
        run_arm_w = is_loco.float() * _smoothstep(0.50, 1.45, v_fwd_cmd) * non_strafe
        hand_tgt = 0.72 * foot_span
        stride_active = torch.clamp(torch.abs(foot_span) / 0.25, 0.0, 1.0)
        r_arm_opp = run_arm_w * (
            3.20 * stride_active * torch.exp(-7.5 * (hand_span - hand_tgt) ** 2)
            - 4.50 * torch.abs(hand_span - hand_tgt)
        )

        # Physiological elbow-inertia comfort band (relaxed at idle, ~75-105 deg bent when running/jumping/ducking!)
        active_arm = torch.maximum(move_w, (~is_loco).float())
        elb_hi = -0.12 - 0.78 * torch.maximum(jog_w, (~is_loco).float()) - 0.15 * move_w
        elb_lo = -0.65 - 1.10 * torch.maximum(jog_w, (~is_loco).float()) - 0.25 * move_w
        l_elb_pen = torch.clamp(q_j[:, 14] - elb_hi, min=0.0) ** 2 + torch.clamp(elb_lo - q_j[:, 14], min=0.0) ** 2
        r_elb_pen = torch.clamp(q_j[:, 21] - elb_hi, min=0.0) ** 2 + torch.clamp(elb_lo - q_j[:, 21], min=0.0) ** 2
        abd_max = torch.where(is_duck, torch.full_like(up_z, 0.24), torch.full_like(up_z, 0.30))
        abd_pen = (
            torch.clamp(q_j[:, 12] - abd_max, min=0.0) ** 2
            + torch.clamp(q_j[:, 19] - abd_max, min=0.0) ** 2
            + torch.clamp(0.05 - q_j[:, 12], min=0.0) ** 2
            + torch.clamp(0.05 - q_j[:, 19], min=0.0) ** 2
        )
        wrist_pen = q_j[:, 15] ** 2 + q_j[:, 16] ** 2 + q_j[:, 17] ** 2 + q_j[:, 22] ** 2 + q_j[:, 23] ** 2 + q_j[:, 24] ** 2
        idle_arm_w = is_loco.float() * (1.0 - move_w) * (torch.abs(self.cmd_wz) < 0.20).float()
        r_idle_arms = idle_arm_w * 0.90 * torch.exp(-4.0 * (q_j[:, 11] ** 2 + q_j[:, 18] ** 2 + (q_j[:, 14] + 0.25) ** 2 + (q_j[:, 21] + 0.25) ** 2))
        r_arm_mech = (
            r_arm_opp
            + r_idle_arms
            + active_arm * 0.75 * torch.exp(-4.5 * (l_elb_pen + r_elb_pen) - 8.0 * abd_pen)
            - 2.6 * (l_elb_pen + r_elb_pen)
            - 4.2 * abd_pen
            - 0.35 * wrist_pen
        )

        # Zero stance foot horizontal slip (crisp rubber-shoe grip, zero skating!)
        lf_vxy2 = torch.sum(((lf_p[:, 0:2] - self.prev_xpos[:, self.l_foot_bid, 0:2]) / 0.02) ** 2, dim=-1)
        rf_vxy2 = torch.sum(((rf_p[:, 0:2] - self.prev_xpos[:, self.r_foot_bid, 0:2]) / 0.02) ** 2, dim=-1)
        r_slip = -0.62 * valid_sm * (is_loco | is_duck).float() * (l_on * torch.clamp(lf_vxy2, max=4.0) + r_on * torch.clamp(rf_vxy2, max=4.0))

        # =====================================================================
        # 6. TASK VELOCITY, BILATERAL ATHLETIC JUMP & SLEEK PARKOUR LOW-DUCK
        # =====================================================================
        v_err2 = (v_fwd_t - self.cmd_vx) ** 2 + 4.00 * (v_lat_t - self.cmd_vy) ** 2
        # Linear forward-progress slope gives immediate strong gradient even when v_err is large (breaks standing-safe trap!)
        v_prog = torch.where(
            self.cmd_vx > 0.25,
            2.80 * torch.clamp(v_fwd_t / torch.clamp(self.cmd_vx, min=0.5), -0.4, 1.10) - 0.80 * torch.abs(v_fwd_t - self.cmd_vx),
            torch.zeros_like(v_fwd_t),
        )
        r_vel_loco = 4.20 * torch.exp(-0.80 * v_err2) + 2.80 * torch.exp(-3.40 * v_err2) + v_prog
        r_wz_loco = 1.40 * torch.exp(-3.2 * ((wz - self.cmd_wz) ** 2))
        r_idle_still = (is_loco & (v_cmd_mag < 0.14) & (torch.abs(self.cmd_wz) < 0.15)).float() * (
            2.00 * torch.exp(-14.0 * (v_fwd_t ** 2 + v_lat_t ** 2) - 48.0 * (th_roll ** 2))
        )

        # BILATERAL MIRROR-SYMMETRIC UPRIGHT ATHLETIC JUMP (54f = 14f launch + 28f flight + 12f controlled landing absorb!)
        j_crouch = is_jump & (skill_u >= 0.00) & (skill_u <= 0.15)
        j_push = is_jump & (skill_u >= 0.10) & (skill_u <= 0.34)
        j_air = is_jump & (skill_u >= 0.20) & (skill_u <= 0.56)
        j_peak = is_jump & (skill_u >= 0.28) & (skill_u <= 0.52)
        j_extend = is_jump & (skill_u > 0.56) & (skill_u <= 0.76)
        j_absorb = is_jump & (skill_u > 0.76)
        j_land = is_jump & (skill_u > 0.56)
        # Strict upright gate: zero reward if torso pitches past ~30 deg (kills front-flip cheat!)
        j_up_gate = torch.clamp((up_z - 0.80) / 0.16, 0.0, 1.0) * (head_z_rel > (rz_rel + 0.38)).float()
        # Only count feet tucked cleanly UNDER pelvis (never inverted above hips in a somersault!)
        safe_min_ft = torch.minimum(min_foot_z, torch.clamp(rz_rel - 0.24, min=0.0))
        safe_max_ft = torch.minimum(max_foot_z, torch.clamp(rz_rel - 0.18, min=0.0))
        hit_j_high = j_air & (rz_rel > 1.16) & (safe_min_ft > 0.42) & (up_z > 0.85) & (head_z_rel > 1.56)
        self.jump_cleared_high.copy_(torch.where(hit_j_high, torch.ones_like(self.jump_cleared_high), self.jump_cleared_high))

        # Upward hand swing velocity during explosive push-off (+15% human vertical jump mechanics!)
        hand_vz = 0.5 * ((lh_p[:, 2] - self.prev_xpos[:, self.l_hand_bid, 2]) + (rh_p[:, 2] - self.prev_xpos[:, self.r_hand_bid, 2])) / 0.02
        r_j_cr = 4.00 * j_crouch.float() * j_up_gate * torch.exp(-18.0 * (rz_rel - 0.74) ** 2)
        r_j_push = j_push.float() * j_up_gate * (
            18.50 * torch.clamp(self.qvel[:, 2] / 2.8, 0.0, 1.75)
            + 4.50 * torch.clamp(hand_vz / 2.4, 0.0, 1.40)
            + 3.50 * torch.exp(-10.0 * (pel_pitch - 0.08) ** 2 - 28.0 * (pel_roll ** 2))
        )
        r_j_apex = j_air.float() * j_up_gate * (
            18.50 * torch.clamp((rz_rel - 0.90) / 0.42, 0.0, 1.50)
            + 16.50 * torch.clamp((safe_min_ft - 0.08) / 0.48, 0.0, 1.45)
            + 3.50 * torch.clamp((safe_max_ft - 0.14) / 0.56, 0.0, 1.35)
            + 5.00 * (rz_rel > 1.06).float() * torch.exp(-0.8 * (v_fwd_t - self.cmd_vx) ** 2 - 3.5 * (v_lat_t ** 2))
            + 4.00 * (rz_rel > 1.06).float() * torch.exp(-12.0 * (pel_pitch - 0.08) ** 2 - 28.0 * (pel_roll ** 2))
            + 2.50 * (rz_rel > 1.06).float() * torch.exp(-0.6 * (wx_loc ** 2 + wy_loc ** 2 + wz ** 2))
        )
        # Explicit leg extension down toward floor during u in (0.56..0.76] (touchdown prep!)
        leg_ext = rz_rel - min_foot_z
        r_j_ext = j_extend.float() * (0.20 + 0.80 * self.jump_cleared_high) * j_up_gate * (
            14.00 * torch.exp(-16.0 * (leg_ext - 0.86) ** 2)
            + 8.00 * torch.exp(-14.0 * (pel_pitch - 0.08) ** 2 - 32.0 * (pel_roll ** 2))
            + 6.00 * torch.exp(-0.9 * (v_fwd_t - self.cmd_vx) ** 2 - 3.5 * (v_lat_t ** 2))
        )
        # Controlled springy touchdown & upright rebound DURING u in (0.76..1.00] (feet stay planted -> rz rebounds to 0.88m!)
        r_j_abs = j_absorb.float() * (0.15 + 0.85 * self.jump_cleared_high) * (
            20.00 * torch.exp(-14.0 * (rz_rel - 0.88) ** 2) * (up_z > 0.86).float() * (rz_rel > 0.66).float()
            + 10.00 * torch.maximum(l_on, r_on) * (up_z > 0.86).float() * (rz_rel > 0.66).float()
            + 9.00 * torch.exp(-0.9 * (v_fwd_t - self.cmd_vx) ** 2 - 3.5 * (v_lat_t ** 2)) * (rz_rel > 0.68).float()
            + 8.00 * torch.exp(-18.0 * (th_pitch - 0.10) ** 2 - 36.0 * (th_roll ** 2)) * (head_z_rel > 1.32).float()
        )
        r_j_prep = r_j_ext + r_j_abs
        # Post-touchdown sprint continuation jackpot during in_j_grace (26 frames after jump exit!)
        r_j_stick = in_j_grace.float() * (0.15 + 0.85 * self.jump_cleared_high) * (
            18.00 * torch.exp(-16.0 * (rz_rel - 0.89) ** 2) * (up_z > 0.86).float() * (rz_rel > 0.72).float()
            + 9.00 * torch.exp(-0.9 * (v_fwd_t - self.cmd_vx) ** 2 - 3.5 * (v_lat_t ** 2)) * (rz_rel > 0.74).float()
            + 7.00 * torch.exp(-20.0 * (th_pitch - 0.12) ** 2 - 36.0 * (th_roll ** 2)) * (head_z_rel > 1.38).float()
        )
        r_j_land = r_j_prep + r_j_stick
        r_jump_task = r_j_cr + r_j_push + r_j_apex + r_j_prep

        # SLEEK ATHLETIC FORWARD PARKOUR LOW-DUCK SPRINT (ZERO Matrix backward limbo, ZERO sideways lean, 34-38cm clear under 1.34m beam!)
        # Strictly non-negative shaping -> ZERO suicide trap + smooth linear gradient from backward limbo (-0.55m) -> forward crouch (+0.34m)!
        d_enter = is_duck & (skill_u < 0.12)
        d_glide = is_duck & (skill_u >= 0.12) & (skill_u <= 0.78)
        d_stand = (is_duck & (skill_u > 0.78)) | in_d_grace
        hd_y_rel = -sy * (hd_p[:, 0] - ppos[:, 0]) + cy * (hd_p[:, 1] - ppos[:, 1])
        fwd_prog = torch.clamp((head_x_rel + 0.55) / 0.88, 0.0, 1.0)
        pit_prog = torch.clamp((th_pitch + 1.15) / 1.80, 0.0, 1.0)
        lum_prog = torch.clamp((q_j[:, 0] + 0.60) / 0.85, 0.0, 1.0)
        tho_prog = torch.clamp((q_j[:, 3] + 0.45) / 0.70, 0.0, 1.0)
        lat_sym = torch.exp(-16.0 * (th_roll ** 2) - 18.0 * (q_j[:, 1] ** 2 + q_j[:, 4] ** 2) - 24.0 * (hd_y_rel ** 2))
        duck_fwd_gate = (
            _smoothstep(0.02, 0.20, head_x_rel)
            * _smoothstep(0.10, 0.38, th_pitch)
            * (q_j[:, 0] > -0.02).float()
            * (q_j[:, 3] > -0.02).float()
            * lat_sym
        )
        hit_d_low = (
            d_glide
            & (head_z_rel < 1.08) & (head_z_rel > 0.74)
            & (rz_rel < 0.76) & (up_z > 0.62)
            & (head_x_rel > 0.12) & (th_pitch > 0.25)
            & (q_j[:, 0] > -0.02) & (q_j[:, 3] > -0.02)
            & (torch.abs(th_roll) < 0.24)
        )
        self.duck_cleared_low.copy_(torch.where(hit_d_low, torch.ones_like(self.duck_cleared_low), self.duck_cleared_low))
        d_up_ok = (head_z_rel > 0.74).float() * (up_z > 0.60).float()
        d_low_gate = torch.clamp((1.18 - head_z_rel) / 0.16, 0.0, 1.0)
        # Keep hands/elbows tucked sleekly near ribs during duck (strictly non-negative reward!)
        duck_arm_ok = torch.exp(-6.0 * (torch.clamp(q_j[:, 11] - 0.35, min=0.0) ** 2 + torch.clamp(q_j[:, 18] - 0.35, min=0.0) ** 2))
        r_d_enter = d_enter.float() * (
            5.50 * fwd_prog + 5.00 * pit_prog + 3.50 * lum_prog + 3.00 * tho_prog + 3.00 * lat_sym
            + 4.00 * torch.exp(-0.9 * (v_fwd_t - self.cmd_vx) ** 2 - 4.0 * (v_lat_t ** 2))
        )
        r_d_glide = d_glide.float() * (
            6.50 * fwd_prog + 6.00 * pit_prog + 4.00 * lum_prog + 4.00 * tho_prog + 3.00 * lat_sym
            + duck_fwd_gate * d_up_ok * d_low_gate * (
                15.00 * torch.exp(-22.0 * (head_z_rel - 0.96) ** 2)
                + 10.50 * torch.exp(-20.0 * (rz_rel - 0.64) ** 2)
                + 9.00 * torch.exp(-0.85 * (v_fwd_t - self.cmd_vx) ** 2 - 4.0 * (v_lat_t ** 2))
                + 6.00 * torch.exp(-8.0 * (th_pitch - 0.68) ** 2 - 12.0 * (head_x_rel - 0.34) ** 2)
                + 3.00 * duck_arm_ok
            )
        )
        r_d_stand = d_stand.float() * (0.12 + 0.88 * self.duck_cleared_low) * (
            12.00 * torch.exp(-18.0 * (rz_rel - 0.92) ** 2) * (up_z > 0.85).float()
            + 6.50 * torch.exp(-0.85 * (v_fwd_t - torch.clamp(self.cmd_vx, min=2.4)) ** 2 - 3.5 * (v_lat_t ** 2))
            + 5.00 * (head_z_rel > 1.34).float() * lat_sym * (q_j[:, 0] > -0.02).float()
        )
        beam_pen = -8.5 * (ceil_now < 1.8).float() * torch.clamp(head_z_rel - (ceil_now - 0.24), min=0.0)
        r_duck_task = r_d_enter + r_d_glide + r_d_stand + beam_pen

        r_task = torch.where(
            is_loco,
            r_vel_loco + r_wz_loco + r_idle_still + r_j_land * in_j_grace.float() + r_d_stand * in_d_grace.float(),
            torch.where(is_jump, r_jump_task, r_duck_task),
        )

        # Course progress rewards on Physical Parkour Strip & Physical Staircase Strip
        is_pk_env = self.env_role == 3
        is_st_env = self.env_role == 4
        r_course = (
            is_pk_env.float() * (2.00 * torch.clamp(v_fwd_t / 3.6, -0.2, 1.2) + 1.30 * torch.exp(-12.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2))
            + is_st_env.float() * (2.50 * torch.clamp(ppos[:, 0] / 8.5, 0.0, 1.0) * (up_z > 0.80).float() + 1.80 * torch.exp(-18.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2))
        )

        # =====================================================================
        # 7. TRUE METABOLIC COST OF TRANSPORT + CUBIC MUSCLE FATIGUE + MIN-JERK!
        #    Rewards ballistic passive swing & elastic Achilles recoil; NEVER starves arm swing!
        # =====================================================================
        explosive_phase = (is_jump & (skill_u <= 0.66)) | (is_duck & ((skill_u < 0.18) | (skill_u > 0.68)))
        sm_scale = torch.where(is_jump & (skill_u <= 0.66), torch.zeros_like(up_z),
                   torch.where(explosive_phase, torch.full_like(up_z, 0.12), torch.ones_like(up_z)))

        tau_ratio = torch.abs(self.act_force / self.gear_t)
        # Dimensionless Metabolic Cost of Transport (positive mechanical power / (m*g*v)) + Cubic Muscle Fatigue!
        pos_power = torch.sum(torch.clamp(self.act_force * qd_j, min=0.0), dim=-1)
        cot = torch.clamp(pos_power / (self.total_mass * 9.81 * torch.clamp(v_cmd_mag, min=1.0)), max=6.0)
        fatigue3 = torch.mean(torch.clamp(tau_ratio, max=1.5) ** 3, dim=-1)
        tau_norm2 = torch.mean(torch.clamp(tau_ratio, max=1.5) ** 2, dim=-1)
        r_metab = valid_sm * sm_scale * (-0.28 * cot - 0.65 * fatigue3 - 0.18 * tau_norm2)

        # Minimum-jerk smoothness (penalizes twitch `d2_act` NOT athletic velocity -> crisp arm pump & jump snap!)
        act_cur = torch.clamp(self._act_in, -1.0, 1.0)
        d1_act = torch.mean((act_cur - self.prev_act) ** 2, dim=-1)
        d2_act = torch.mean((act_cur - 2.0 * self.prev_act + self.prev2_act) ** 2, dim=-1)
        dtau = torch.mean(((self.act_force - self.prev_force) / self.gear_t) ** 2, dim=-1)
        qdd_norm = torch.mean(((qd_j - self.prev_qd) / 18.0) ** 2, dim=-1)
        r_smooth = valid_sm * sm_scale * (-0.55 * d1_act - 2.40 * d2_act - 1.15 * dtau - 0.45 * qdd_norm)

        # Soft Eccentric Impact Absorption (springy knee/ankle shock absorption!)
        dvz_shock = torch.clamp((self.qvel[:, 2] - self.prev_vz) - 1.5, min=0.0)
        r_impact = -0.45 * valid_sm * ((~is_jump) | j_land).float() * (dvz_shock ** 2)

        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act_cur)
        self.prev_force.copy_(self.act_force)
        self.prev_qd.copy_(qd_j)

        # Diagnostics (sanitized against rare divergent reset frames; jump peaks count ONLY when upright!)
        is_up_j = is_jump & (up_z > 0.84) & (head_z_rel > (rz_rel + 0.38))
        self.diag_jump_peak_rz.copy_(torch.where(is_up_j, torch.maximum(self.diag_jump_peak_rz, torch.nan_to_num(rz_rel, nan=0.0)), self.diag_jump_peak_rz))
        self.diag_jump_peak_ft.copy_(torch.where(is_up_j, torch.maximum(self.diag_jump_peak_ft, torch.nan_to_num(safe_min_ft, nan=0.0)), self.diag_jump_peak_ft))
        self.diag_duck_min_hd.copy_(torch.where(d_glide, torch.minimum(self.diag_duck_min_hd, torch.nan_to_num(head_z_rel, nan=2.0)), self.diag_duck_min_hd))
        self.diag_duck_hdx.copy_(torch.where(d_glide, torch.nan_to_num(head_x_rel, nan=0.0), self.diag_duck_hdx))
        self.diag_lat_sep.copy_(torch.nan_to_num(lat_sep, nan=0.14))
        self.diag_lyaw_abs.copy_(torch.nan_to_num(torch.abs(L_yaw), nan=0.5))
        self.diag_arm_opp.copy_(torch.nan_to_num(torch.clamp(foot_span * hand_span, -0.5, 0.5), nan=0.0))
        self.diag_fspan.copy_(torch.nan_to_num(torch.abs(foot_span), nan=0.0))

        # Optional Decaying Newborn Spinal Stepping Reflex (training-only scaffold, anneals 1.0 -> 0.00 -> ZERO runtime prior!)
        # Strictly mirror-symmetric LOCO-only scaffold so alternating single-leg strides lock in fast before pure mechanics take over!
        rw = float(self.reflex_weight)
        if rw > 1e-4:
            zero_m = torch.zeros_like(self.skill_mode)
            zero_u = torch.zeros_like(skill_u)
            q_ref_sc, _, _, _ = eval_procedural_pose_gpu(
                self.cmd_vx, self.cmd_vy, self.cmd_wz, self.cmd_ax, slope,
                self.phase, zero_m, zero_u, self.jnt_min, self.jnt_max,
            )
            # Narrow inline hip abduction override on scaffold (matches athletic 10-13cm centerline, never bow-legged!)
            q_ref_sc[:, 26] = torch.clamp(q_ref_sc[:, 26] - 0.045, -0.15, 0.12)
            q_ref_sc[:, 33] = torch.clamp(q_ref_sc[:, 33] - 0.045, -0.15, 0.12)
            dq_lo = q_j[:, 25:39] - q_ref_sc[:, 25:39]
            dq_ar = torch.cat([q_j[:, 11:15] - q_ref_sc[:, 11:15], q_j[:, 18:22] - q_ref_sc[:, 18:22]], dim=-1)
            r_reflex = rw * is_loco.float() * (~in_d_grace).float() * (~in_j_grace).float() * (
                3.40 * torch.exp(-0.75 * torch.sum(dq_lo ** 2, dim=-1))
                + 2.20 * torch.exp(-1.10 * torch.sum(dq_ar ** 2, dim=-1))
            )
        else:
            r_reflex = torch.zeros_like(up_z)

        # Gate posture/mechanics strongly by velocity tracking, alternating stride, AND jump airtime (kills grounded-jump cheat!)
        vel_gate = torch.where(is_loco & (v_cmd_mag > 0.30) & (~in_d_grace) & (~in_j_grace), 0.08 + 0.92 * torch.exp(-0.85 * v_err2), torch.ones_like(up_z))
        jump_air_gate = torch.where(j_peak, torch.clamp((rz_rel - 0.92) / 0.28, 0.0, 1.0), torch.ones_like(up_z))
        stride_gate = torch.where(
            is_loco & (v_fwd_cmd > 0.45) & (non_strafe > 0.5) & (~in_d_grace) & (~in_j_grace),
            0.22 + 0.78 * torch.exp(-4.5 * (foot_span - span_tgt) ** 2),
            torch.ones_like(up_z),
        )
        r_mechanics = vel_gate * stride_gate * jump_air_gate * (r_poise_loco + r_gaze + r_narrow + r_arm_mech + r_angmom + r_head_dir + 0.40) + vel_gate * (r_cpg + r_reflex)
        reward = 0.22 * (r_mechanics + r_posture_pen + r_narrow_pen + r_task + r_course + r_slip + r_metab + r_smooth + r_impact + r_vestibular)

        # Clean termination (strict uprightness during jump kills front-flips; strictly non-negative jump rewards eliminate suicide!)
        bad_num = torch.isnan(self.qpos).any(dim=-1) | torch.isnan(self.qvel).any(dim=-1) | torch.isnan(self.xpos).any(dim=-1).any(dim=-1) | (rz_rel > 2.6)
        duck_safe = is_duck | in_d_grace
        fallen_loco = (~duck_safe) & (~is_jump) & ((rz_rel < 0.48) | (up_z < 0.52))
        fallen_jump = is_jump & ((rz_rel < 0.45) | (up_z < 0.65) | (head_z_rel < rz_rel + 0.20))
        fallen_duck = duck_safe & ((head_z_rel < 0.58) | (up_z < 0.50) | (rz_rel < 0.38))
        fallen = fallen_loco | fallen_jump | fallen_duck | bad_num

        pk_done = is_pk_env & (ppos[:, 0] > 30.5)
        st_done = is_st_env & (ppos[:, 0] > 9.2)
        timeout = (self.step_buf >= self.max_steps) | pk_done | st_done
        dones = fallen | timeout

        reward = torch.where(fallen, torch.full_like(reward, -2.0), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=8.0, neginf=-2.5)

        self._rew_buf.copy_(reward)
        self._done_buf.copy_(dones)

        self._reset_masked(dones)
        obs_reset = self._compute_obs()
        self.obs_buf.copy_(torch.where(dones.unsqueeze(-1), obs_reset, obs))

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._act_in.copy_(action)
        self._pre_physics()
        for g in self.step_graphs:
            wp.capture_launch(g)
        self._post_physics()
        return self.obs_buf, self._rew_buf, self._done_buf
