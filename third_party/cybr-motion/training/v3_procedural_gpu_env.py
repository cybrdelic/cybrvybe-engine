"""
CYBR MOTION V3 — Pure Dynamics-Consistent Procedural-IK -> Zero-Root (`0.0 N / 0.0 Nm`) Athletic & Parkour GPU Env.

100% CUDA-Graphed 2,048-environment `mujoco_warp` GPU training environment:
  - ZERO proprietary mocap (100% first-party `procedural_ik_prior.py` analytical 2-bone-IK + SLIP dynamics!)
  - ZERO invisible pelvis god-forces (`xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0]` ALWAYS!)
  - Multi-material physics (`floor=0.20`, `shoes=1.25`, `hands=0.80`, `athletic pants=0.22` for true floor slides!)
  - Unlocked biomechanical action residuals (`legs ±0.72`, `arms ±0.38`, `spine ±0.24`) + true biomechanical
    optimality rewards (metabolic torque/power minimization, minimum joint jerk, soft impact absorption,
    natural counter-rotation, and zero-slip stance traction!).
  - Single unified 186-D -> 39-D neural policy covering:
      * Idle <-> Walk <-> Jog <-> Sprint (0..4.4 m/s), sharp starts/stops, banked 360-deg curves, 360-deg omni
      * Real 0N/0Nm muscle-driven crouch -> triple-extension takeoff -> hurdler tuck jumps over physical hurdles/vaults
      * Real 0N/0Nm grounded floor-contact slides (pelvis ~0.24m, head < 0.95m under physical 1.34m beams) -> stand-up!
      * Real 10-deg smooth wedge ramp climb, elevated 0.92m deck drop-off, physical 17x34cm stairs, & random shoves!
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
from build_v3_parkour_xml import OUT_V3_XML, build_v3_parkour_xml
from procedural_ik_prior import (
    ACT_DIM,
    eval_procedural_prior_with_vel_gpu,
    procedural_cadence_gpu,
)

KEY_DOF_IDX = [
    0, 1, 3,
    11, 12, 14,
    18, 19, 21,
    25, 26, 27, 28, 29,
    32, 33, 34, 35, 36,
]
KEY_BODIES = ("head", "l_hand", "r_hand", "l_foot", "r_foot")

# 1 + 3 + 3 + 3 + 39 + 39 + 15 + 19 + 39 + 9 + 8 + 8 = 186
V3_OBS_DIM = 186
JUMP_DUR_STEPS = 42    # 0.84 s @ 50 Hz
SLIDE_DUR_STEPS = 44   # 0.88 s @ 50 Hz (high-speed parkour low-duck sprint-skim!)


def quat_to_rot_cols_gpu(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fwd = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)], dim=-1)
    up = torch.stack([2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    return fwd, up


def wrap_pi_gpu(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def eval_world_height_v3_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Closed-form exact floor/obstacle top height across ALL 3 GPU arenas (CUDA-Graph safe!)."""
    z = torch.zeros_like(x)

    # 1. Staircase strip: y in [36, 60]
    in_st = (y >= 36.0) & (y <= 60.0)
    z_st = torch.zeros_like(x)
    z_st = torch.where((x >= 1.83) & (x < 2.17), torch.full_like(x, 0.17), z_st)
    z_st = torch.where((x >= 2.17) & (x < 2.51), torch.full_like(x, 0.34), z_st)
    z_st = torch.where((x >= 2.51) & (x < 2.85), torch.full_like(x, 0.51), z_st)
    z_st = torch.where((x >= 2.85) & (x < 3.19), torch.full_like(x, 0.68), z_st)
    z_st = torch.where((x >= 3.19) & (x < 3.53), torch.full_like(x, 0.85), z_st)
    z_st = torch.where((x >= 3.53) & (x < 6.27), torch.full_like(x, 1.02), z_st)
    z_st = torch.where((x >= 6.27) & (x < 6.63), torch.full_like(x, 0.85), z_st)
    z_st = torch.where((x >= 6.63) & (x < 6.99), torch.full_like(x, 0.68), z_st)
    z_st = torch.where((x >= 6.99) & (x < 7.35), torch.full_like(x, 0.51), z_st)
    z_st = torch.where((x >= 7.35) & (x < 7.71), torch.full_like(x, 0.34), z_st)
    z_st = torch.where((x >= 7.71) & (x < 8.07), torch.full_like(x, 0.17), z_st)
    z = torch.where(in_st, z_st, z)

    # 2. Cyber-Sandbox Parkour & Ramp strip: y in [-60, -36]
    in_pk = (y >= -60.0) & (y <= -36.0)
    z_pk = torch.zeros_like(x)
    z_pk = torch.where((x >= 3.85) & (x <= 4.15), torch.full_like(x, 0.50), z_pk)    # hurdle
    z_pk = torch.where((x >= 14.05) & (x <= 14.95), torch.full_like(x, 0.78), z_pk)  # vault box
    z_ramp = torch.clamp((x - 18.0) / 5.20, 0.0, 1.0) * 0.92
    z_pk = torch.where((x >= 18.0) & (x < 23.2), z_ramp, z_pk)                       # 10-deg smooth ramp
    z_pk = torch.where((x >= 23.2) & (x <= 27.6), torch.full_like(x, 0.92), z_pk)    # elevated deck
    z = torch.where(in_pk, z_pk, z)
    return z


def eval_support_ground_v3_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Walkable ground height EXCLUDING jumpable hurdles/vault boxes (so jump clearance measures height above flat floor!)."""
    z = torch.zeros_like(x)
    in_st = (y >= 36.0) & (y <= 60.0)
    if True:
        z_st = torch.zeros_like(x)
        z_st = torch.where((x >= 1.83) & (x < 2.17), torch.full_like(x, 0.17), z_st)
        z_st = torch.where((x >= 2.17) & (x < 2.51), torch.full_like(x, 0.34), z_st)
        z_st = torch.where((x >= 2.51) & (x < 2.85), torch.full_like(x, 0.51), z_st)
        z_st = torch.where((x >= 2.85) & (x < 3.19), torch.full_like(x, 0.68), z_st)
        z_st = torch.where((x >= 3.19) & (x < 3.53), torch.full_like(x, 0.85), z_st)
        z_st = torch.where((x >= 3.53) & (x < 6.27), torch.full_like(x, 1.02), z_st)
        z_st = torch.where((x >= 6.27) & (x < 6.63), torch.full_like(x, 0.85), z_st)
        z_st = torch.where((x >= 6.63) & (x < 6.99), torch.full_like(x, 0.68), z_st)
        z_st = torch.where((x >= 6.99) & (x < 7.35), torch.full_like(x, 0.51), z_st)
        z_st = torch.where((x >= 7.35) & (x < 7.71), torch.full_like(x, 0.34), z_st)
        z_st = torch.where((x >= 7.71) & (x < 8.07), torch.full_like(x, 0.17), z_st)
        z = torch.where(in_st, z_st, z)
    in_pk = (y >= -60.0) & (y <= -36.0)
    z_pk = torch.zeros_like(x)
    z_ramp = torch.clamp((x - 18.0) / 5.20, 0.0, 1.0) * 0.92
    z_pk = torch.where((x >= 18.0) & (x < 23.2), z_ramp, z_pk)
    z_pk = torch.where((x >= 23.2) & (x <= 27.6), torch.full_like(x, 0.92), z_pk)
    return torch.where(in_pk, z_pk, z)


def eval_ceiling_clearance_v3_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Overhead ceiling clearance (1.34m under the physical overhead slide portal at y in [-60,-36], x in [7.2, 9.6])."""
    in_portal = (y >= -60.0) & (y <= -36.0) & (x >= 7.2) & (x <= 9.6)
    return torch.where(in_portal, torch.full_like(x, 1.34), torch.full_like(x, 2.50))


@wp.kernel
def _lerp_ctrl_v3_kernel(
    q_prev: wp.array2d(dtype=float),
    q_new: wp.array2d(dtype=float),
    w: float,
    ctrl_out: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    ctrl_out[i, j] = q_prev[i, j] + w * (q_new[i, j] - q_prev[i, j])


def get_v3_act_scale() -> np.ndarray:
    """V3.5 Sober Athlete residual authority: unlocked legs for 0N jumps/slides, disciplined upper body for zero drunk sway!"""
    sc = np.full(ACT_DIM, 0.16, dtype=np.float32)
    for i, jn in enumerate(JOINT_NAMES):
        if any(k in jn for k in ("hip_flex_", "knee_flex_", "ankle_flex_")):
            sc[i] = 0.95
        elif any(k in jn for k in ("hip_abd_", "hip_rot_", "ankle_inv_")):
            sc[i] = 0.30
        elif any(k in jn for k in ("lumbar_", "thorax_")):
            sc[i] = 0.13
        elif any(k in jn for k in ("shoulder_flex_", "elbow_flex_")):
            sc[i] = 0.24
        elif any(k in jn for k in ("shoulder_abd_", "shoulder_rot_")):
            sc[i] = 0.18
        elif any(k in jn for k in ("neck_", "head_")):
            sc[i] = 0.07
        elif any(k in jn for k in ("wrist_", "pronation_", "toe_")):
            sc[i] = 0.12
    return sc


def get_v3_alpha_vec() -> np.ndarray:
    """Fast 20ms leg balance reflex (0.78) + silky twitch-free arms (0.38) + rock-steady spine/head (0.30)."""
    a = np.full(ACT_DIM, 0.38, dtype=np.float32)
    a[0:11] = 0.30
    a[25:39] = 0.78
    return a


class V3ProceduralZeroRootGPUEnv:
    """100% CUDA-Graphed Zero-Root (`0.0 N / 0.0 Nm`) Procedural-IK -> RL Athletic Parkour GPU Env."""

    def __init__(
        self,
        n_envs: int = 2048,
        device: str = "cuda",
        eval_mode: bool = False,
        max_steps: int = 320,
    ):
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.max_steps = int(max_steps)

        wp.init()
        wp.set_device("cuda:0")

        build_v3_parkour_xml(OUT_V3_XML)
        self.mj_model = mujoco.MjModel.from_xml_path(OUT_V3_XML)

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

        self.act_scale = torch.tensor(get_v3_act_scale(), device=self.device, dtype=torch.float32)
        kp_arr = np.maximum(self.mj_model.actuator_gainprm[:, 0], 1.0)
        kv_arr = np.maximum(self.mj_model.dof_damping[6:45], 0.0)
        self.vel_lead_t = torch.tensor(0.72 * (kv_arr / kp_arr), device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(get_v3_alpha_vec(), device=self.device, dtype=torch.float32)

        self.thorax_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in KEY_BODIES],
            device=self.device,
            dtype=torch.long,
        )
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.key_dof_t = torch.tensor(KEY_DOF_IDX, device=self.device, dtype=torch.long)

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

        # Env curriculum role: 0=flat_loco, 1=flat_jump, 2=flat_slide, 3=parkour_strip, 4=stair_strip
        self.env_role = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.spawn_y_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        # Skill state machine (0=LOCO, 1=JUMP, 2=SLIDE)
        self.skill_mode = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_step = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_dur = torch.full((self.n_envs,), JUMP_DUR_STEPS, device=self.device, dtype=torch.long)
        self.skill_cd = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.post_slide_grace = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.post_jump_grace = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.slide_cleared_low = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.jump_cleared_high = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        # Procedural-IK reference cache
        self.q_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.qd_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.rz_ref = torch.full((self.n_envs,), 0.94, device=self.device, dtype=torch.float32)
        self.pitch_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.roll_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev2_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_force = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_qd = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_lf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)
        self.prev_rf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)
        self.prev_vz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.push_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.push_cd = torch.randint(60, 150, (self.n_envs,), device=self.device, dtype=torch.long)
        self.push_vec = torch.zeros((self.n_envs, 3), device=self.device, dtype=torch.float32)

        self.obs_buf = torch.zeros((self.n_envs, V3_OBS_DIM), device=self.device, dtype=torch.float32)
        self._act_in = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self._rew_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self._done_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        # Diagnostics (updated inside post_physics, zero graph breaks)
        self.diag_jump_peak_rz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.diag_slide_min_rz = torch.full((self.n_envs,), 1.0, device=self.device, dtype=torch.float32)

        # Capture 4 separate 200 Hz Warp physics CUDA graphs (~2.5ms each -> WDDM TDR safe!)
        self.reset_all()
        mjw.step(self.m, self.d)
        wp.synchronize()
        self.step_graphs = []
        for k in range(1, 5):
            with wp.ScopedCapture() as cap:
                wp.launch(
                    _lerp_ctrl_v3_kernel,
                    dim=(self.n_envs, ACT_DIM),
                    inputs=[self.q_tgt_prev_wp, self.q_tgt_new_wp, float(0.25 * k), self.d.ctrl],
                )
                mjw.step(self.m, self.d)
            self.step_graphs.append(cap.graph)

        # Capture PyTorch pre & post CUDA graphs with explicit hardware sync barrier against Warp stream!
        self.reset_all()
        for _ in range(3):
            self._pre_physics()
            torch.cuda.synchronize()
            for g in self.step_graphs:
                wp.capture_launch(g)
            wp.synchronize()
            self._post_physics()
        torch.cuda.synchronize()
        self._pre_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._pre_graph):
            self._pre_physics()
        self._post_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._post_graph):
            self._post_physics()
        self.reset_all()

    def _sense_world_gpu(self, ppos: torch.Tensor, cy: torch.Tensor, sy: torch.Tensor):
        px, py = ppos[:, 0], ppos[:, 1]
        z_p = eval_support_ground_v3_gpu(px, py)
        lf = self.xpos[:, self.l_foot_bid, :]
        rf = self.xpos[:, self.r_foot_bid, :]
        z_l = eval_support_ground_v3_gpu(lf[:, 0], lf[:, 1])
        z_r = eval_support_ground_v3_gpu(rf[:, 0], rf[:, 1])
        z_close = eval_world_height_v3_gpu(px + 0.45 * cy, py + 0.45 * sy)
        z_near = eval_world_height_v3_gpu(px + 0.95 * cy, py + 0.95 * sy)
        z_far = eval_world_height_v3_gpu(px + 1.55 * cy, py + 1.55 * sy)
        z_back = eval_support_ground_v3_gpu(px - 0.35 * cy, py - 0.35 * sy)
        z_base = torch.maximum(z_p, 0.5 * (z_l + z_r))

        # Smooth walkable slope (ignoring sharp vertical hurdles/vault boxes!)
        z_near_supp = eval_support_ground_v3_gpu(px + 0.65 * cy, py + 0.65 * sy)
        slope = torch.clamp((z_near_supp - z_back) / 1.00, -0.45, 0.45)

        ceil_c = eval_ceiling_clearance_v3_gpu(px + 0.55 * cy, py + 0.55 * sy)
        obs_h = torch.clamp(torch.maximum(z_close, torch.maximum(z_near, z_far)) - z_base, 0.0, 1.5)
        return z_base, z_l, z_r, z_close, z_near, z_far, slope, ceil_c, obs_h

    def _compute_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        quat = self.qpos[:, 3:7]
        v_w = self.qvel[:, 0:3]
        w_w = self.qvel[:, 3:6]
        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]

        fwd_w, up_w = quat_to_rot_cols_gpu(quat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, z_close, z_near, z_far, slope, ceil_c, obs_h = self._sense_world_gpu(ppos, cy, sy)
        rz_rel = (ppos[:, 2] - z_base).unsqueeze(-1)

        up_local = torch.stack([cy * up_w[:, 0] + sy * up_w[:, 1], -sy * up_w[:, 0] + cy * up_w[:, 1], up_w[:, 2]], dim=-1)
        v_loc = torch.stack([cy * v_w[:, 0] + sy * v_w[:, 1], -sy * v_w[:, 0] + cy * v_w[:, 1], v_w[:, 2]], dim=-1)
        w_loc = torch.stack([cy * w_w[:, 0] + sy * w_w[:, 1], -sy * w_w[:, 0] + cy * w_w[:, 1], w_w[:, 2]], dim=-1)

        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_scaled = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        kb_w = self.xpos[:, self.key_bid_t, :]
        dx = kb_w[:, :, 0] - ppos[:, 0:1]
        dy = kb_w[:, :, 1] - ppos[:, 1:2]
        kb_lx = cy.unsqueeze(1) * dx + sy.unsqueeze(1) * dy
        kb_ly = -sy.unsqueeze(1) * dx + cy.unsqueeze(1) * dy
        kb_lz = kb_w[:, :, 2] - z_base.unsqueeze(1)
        ee_flat = torch.stack([kb_lx, kb_ly, kb_lz], dim=-1).reshape(self.n_envs, 15)

        q_ref_err = self.q_ref[:, self.key_dof_t] - q_j[:, self.key_dof_t]

        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        bank_tgt = torch.clamp(-self.cmd_vx * self.cmd_wz / 9.81, -0.30, 0.30)
        cmd = torch.stack([
            self.cmd_vx / 4.0,
            self.cmd_vy / 1.5,
            self.cmd_wz / 2.0,
            torch.cos(dyaw),
            torch.sin(dyaw),
            bank_tgt,
            torch.sin(2.0 * math.pi * self.phase),
            torch.cos(2.0 * math.pi * self.phase),
            self.strength_scale,
        ], dim=-1)

        terr_ctx = torch.stack([
            torch.clamp(z_l - z_base, -0.6, 0.6),
            torch.clamp(z_r - z_base, -0.6, 0.6),
            torch.clamp(z_close - z_base, -0.8, 1.0),
            torch.clamp(z_near - z_base, -0.8, 1.0),
            torch.clamp(z_far - z_base, -0.8, 1.0),
            slope,
            torch.clamp(ceil_c, 0.0, 2.5) / 2.5,
            obs_h / 1.5,
        ], dim=-1)

        skill_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        skill_ctx = torch.stack([
            (self.skill_mode == 0).float(),
            (self.skill_mode == 1).float(),
            (self.skill_mode == 2).float(),
            skill_u,
            torch.sin(math.pi * skill_u),
            torch.cos(math.pi * skill_u),
            torch.clamp(self.cmd_ax / 5.0, -1.0, 1.0),
            torch.clamp(self.rz_ref, 0.0, 1.8),
        ], dim=-1)

        obs = torch.cat([
            rz_rel,
            up_local,
            v_loc,
            w_loc,
            q_norm,
            qd_scaled,
            ee_flat,
            q_ref_err,
            self.act_filt,
            cmd,
            terr_ctx,
            skill_ctx,
        ], dim=-1)
        return torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def reset_all(self) -> torch.Tensor:
        mask = torch.ones(self.n_envs, device=self.device, dtype=torch.bool)
        self._reset_masked(mask)
        torch.cuda.synchronize()
        mjw.kinematics(self.m, self.d)
        wp.synchronize()
        self.obs_buf.copy_(self._compute_obs())
        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        return self.obs_buf

    def _reset_masked(self, mask: torch.Tensor):
        n = self.n_envs
        m1 = mask
        m2 = mask.unsqueeze(-1)
        m3 = mask.view(n, 1, 1)

        # V3.5 Sober Athlete Curriculum: 36% flat loco/curves | 22% 0N jumps | 20% slides | 18% parkour+ramp | 4% stairs
        ru = torch.rand(n, device=self.device)
        new_role = torch.where(
            ru < 0.36, torch.zeros(n, device=self.device, dtype=torch.long),
            torch.where(ru < 0.58, torch.ones(n, device=self.device, dtype=torch.long),
            torch.where(ru < 0.78, torch.full((n,), 2, device=self.device, dtype=torch.long),
            torch.where(ru < 0.96, torch.full((n,), 3, device=self.device, dtype=torch.long),
                        torch.full((n,), 4, device=self.device, dtype=torch.long))))
        )

        # Role 0: flat varied commands (idle, walk, jog, sprint, strafe, backpedal, pivot, curves)
        u0 = torch.rand(n, device=self.device)
        vx0 = torch.where(u0 < 0.12, torch.zeros_like(u0),
              torch.where(u0 < 0.34, 0.80 + torch.rand(n, device=self.device) * 0.90,
              torch.where(u0 < 0.56, 1.75 + torch.rand(n, device=self.device) * 1.15,
              torch.where(u0 < 0.82, 2.95 + torch.rand(n, device=self.device) * 1.45,
              torch.where(u0 < 0.91, -(0.65 + torch.rand(n, device=self.device) * 0.50), torch.zeros_like(u0))))))
        vy0 = torch.where(u0 >= 0.91,
                          torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0) * (0.75 + torch.rand(n, device=self.device) * 0.55),
                          torch.zeros_like(u0))
        want_tr0 = (torch.rand(n, device=self.device) < 0.58) & ((vx0 > 0.35) | (u0 < 0.12))
        tr0 = torch.where(want_tr0, (torch.rand(n, device=self.device) * 2.0 - 1.0) * 1.45, torch.zeros_like(u0))

        # Role 1: jump training speeds (1.4..4.3 m/s)
        vx1 = 1.40 + torch.rand(n, device=self.device) * 2.90
        # Role 2: slide training speeds (3.0..4.4 m/s sprint!)
        vx2 = 3.00 + torch.rand(n, device=self.device) * 1.40
        # Role 3: parkour strip sprints (3.2..4.2 m/s)
        vx3 = 3.20 + torch.rand(n, device=self.device) * 1.00
        # Role 4: stair strip pace (0.72..0.98 m/s)
        vx4 = 0.72 + torch.rand(n, device=self.device) * 0.26

        new_vx = torch.where(new_role == 0, vx0,
                 torch.where(new_role == 1, vx1,
                 torch.where(new_role == 2, vx2,
                 torch.where(new_role == 3, vx3, vx4))))
        new_vy = torch.where(new_role == 0, vy0, torch.zeros_like(u0))
        new_tr = torch.where(new_role == 0, tr0, torch.zeros_like(u0))

        # Spawn locations per role
        # Role 3 spawns along the parkour strip approaching: hurdle, slide beam, vault box, 10-deg uphill ramp (28%!), or deck drop!
        upk = torch.rand(n, device=self.device)
        sx_pk = torch.where(upk < 0.20, 1.4 + torch.rand(n, device=self.device) * 1.1,
                torch.where(upk < 0.40, 5.8 + torch.rand(n, device=self.device) * 1.3,
                torch.where(upk < 0.60, 11.4 + torch.rand(n, device=self.device) * 1.3,
                torch.where(upk < 0.88, 16.5 + torch.rand(n, device=self.device) * 5.8,
                            23.8 + torch.rand(n, device=self.device) * 2.4))))
        sy_pk = -48.0 + (torch.rand(n, device=self.device) - 0.5) * 14.0

        st_dn_sp = torch.rand(n, device=self.device) < 0.45
        sx_st = torch.where(st_dn_sp, 4.90 + torch.rand(n, device=self.device) * 1.05, 0.70 + torch.rand(n, device=self.device) * 0.95)
        sy_st = 48.0 + (torch.rand(n, device=self.device) - 0.5) * 14.0

        spawn_x = torch.where(new_role == 3, sx_pk, torch.where(new_role == 4, sx_st, torch.zeros(n, device=self.device)))
        spawn_y = torch.where(new_role == 3, sy_pk, torch.where(new_role == 4, sy_st, torch.zeros(n, device=self.device)))

        yaw_rand = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
        yaw = torch.where((new_role == 3) | (new_role == 4), (torch.rand(n, device=self.device) - 0.5) * 0.12, yaw_rand)
        new_ph = torch.rand(n, device=self.device)
        new_s = 0.88 + torch.rand(n, device=self.device) * 0.22

        # RSI: 75% spawn already in stride at speed (and 25% spawn from 0 speed to learn explosive idle->sprint launch!)
        in_stride = (new_role == 1) | (new_role == 2) | (new_role == 3) | (torch.rand(n, device=self.device) < 0.72)
        sp_vx = torch.where(in_stride, new_vx, torch.zeros_like(new_vx))
        sp_vy = torch.where(in_stride, new_vy, torch.zeros_like(new_vy))

        # Reference State Initialization from our pure Procedural-IK Prior!
        z_sp_ground = eval_support_ground_v3_gpu(spawn_x, spawn_y)
        slp_sp = torch.clamp((eval_support_ground_v3_gpu(spawn_x + 0.5, spawn_y) - z_sp_ground) / 0.5, -0.3, 0.3)
        zero_mode = torch.zeros(n, device=self.device, dtype=torch.long)
        zero_f = torch.zeros(n, device=self.device, dtype=torch.float32)

        # RSI 25% of slide envs right into low floor glide & stand-up transition + 15% of jump envs right into loaded crouch!
        rsi_mid_slide = (new_role == 2) & (torch.rand(n, device=self.device) < 0.28)
        rsi_j_crouch = (new_role == 1) & (torch.rand(n, device=self.device) < 0.18)
        sp_mode = torch.where(rsi_mid_slide, torch.full((n,), 2, device=self.device, dtype=torch.long),
                  torch.where(rsi_j_crouch, torch.ones(n, device=self.device, dtype=torch.long), zero_mode))
        sp_su = torch.where(rsi_mid_slide, 0.30 + torch.rand(n, device=self.device) * 0.40,
                torch.where(rsi_j_crouch, 0.06 + torch.rand(n, device=self.device) * 0.12, zero_f))
        sp_dur = torch.where(rsi_j_crouch, torch.full((n,), JUMP_DUR_STEPS, device=self.device, dtype=torch.long),
                             torch.full((n,), SLIDE_DUR_STEPS, device=self.device, dtype=torch.long))
        sp_sstep = torch.where(rsi_mid_slide | rsi_j_crouch, (sp_su * sp_dur.float()).long(), torch.zeros(n, device=self.device, dtype=torch.long))
        sp_du_dt = torch.where(rsi_mid_slide | rsi_j_crouch, 1.0 / (sp_dur.float() * 0.02), zero_f)

        q_r, qd_r, rz_r, pt_r, rl_r = eval_procedural_prior_with_vel_gpu(
            sp_vx, sp_vy, new_tr, zero_f, slp_sp, new_ph, sp_mode, sp_su, sp_du_dt, self.jnt_min, self.jnt_max
        )

        new_qpos = torch.zeros_like(self.qpos)
        new_qpos[:, 0] = spawn_x
        new_qpos[:, 1] = spawn_y
        new_qpos[:, 2] = z_sp_ground + rz_r + 0.015
        # ZYX Euler (yaw, pitch, roll) -> quat (w, x, y, z)
        cy, sy_ = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        cp, sp_ = torch.cos(0.5 * pt_r), torch.sin(0.5 * pt_r)
        cr, sr_ = torch.cos(0.5 * rl_r), torch.sin(0.5 * rl_r)
        new_qpos[:, 3] = cy * cp * cr + sy_ * sp_ * sr_
        new_qpos[:, 4] = cy * cp * sr_ - sy_ * sp_ * cr
        new_qpos[:, 5] = cy * sp_ * cr + sy_ * cp * sr_
        new_qpos[:, 6] = sy_ * cp * cr - cy * sp_ * sr_

        q_sp_j = torch.clamp(q_r + torch.randn_like(q_r) * 0.02, self.jnt_min, self.jnt_max)
        new_qpos[:, 7:46] = q_sp_j

        new_qvel = torch.zeros_like(self.qvel)
        v_fwd0 = sp_vx * torch.where(rsi_mid_slide, torch.full_like(sp_vx, 0.85), torch.full_like(sp_vx, 0.92))
        new_qvel[:, 0] = v_fwd0 * torch.cos(yaw) - sp_vy * torch.sin(yaw)
        new_qvel[:, 1] = v_fwd0 * torch.sin(yaw) + sp_vy * torch.cos(yaw)
        new_qvel[:, 6:45] = qd_r * 0.50

        self.qpos.copy_(torch.where(m2, new_qpos, self.qpos))
        self.qvel.copy_(torch.where(m2, new_qvel, self.qvel))

        self.env_role.copy_(torch.where(m1, new_role, self.env_role))
        self.spawn_y_ref.copy_(torch.where(m1, spawn_y, self.spawn_y_ref))
        self.skill_mode.copy_(torch.where(m1, sp_mode, self.skill_mode))
        self.skill_step.copy_(torch.where(m1, sp_sstep, self.skill_step))
        self.skill_dur.copy_(torch.where(m1, sp_dur, self.skill_dur))
        # Role 1 & 2 trigger their first jump/slide soon after spawn (18..42 steps = 0.36..0.84s)!
        init_cd = torch.where((new_role == 1) | (new_role == 2), torch.randint(18, 42, (n,), device=self.device), torch.randint(30, 80, (n,), device=self.device))
        self.skill_cd.copy_(torch.where(m1, init_cd, self.skill_cd))
        self.post_slide_grace.copy_(torch.where(m1, torch.zeros_like(self.post_slide_grace), self.post_slide_grace))
        self.post_jump_grace.copy_(torch.where(m1, torch.zeros_like(self.post_jump_grace), self.post_jump_grace))
        self.slide_cleared_low.copy_(torch.where(m1, torch.where(rsi_mid_slide, torch.ones_like(self.slide_cleared_low), torch.zeros_like(self.slide_cleared_low)), self.slide_cleared_low))
        self.jump_cleared_high.copy_(torch.where(m1, torch.zeros_like(self.jump_cleared_high), self.jump_cleared_high))

        self.phase.copy_(torch.where(m1, new_ph, self.phase))
        self.q_ref.copy_(torch.where(m2, q_r, self.q_ref))
        self.qd_ref.copy_(torch.where(m2, qd_r, self.qd_ref))
        self.rz_ref.copy_(torch.where(m1, rz_r, self.rz_ref))
        self.pitch_ref.copy_(torch.where(m1, pt_r, self.pitch_ref))
        self.roll_ref.copy_(torch.where(m1, rl_r, self.roll_ref))

        self.act_filt.copy_(torch.where(m2, torch.zeros_like(self.act_filt), self.act_filt))
        self.prev_act.copy_(torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act))
        self.prev2_act.copy_(torch.where(m2, torch.zeros_like(self.prev2_act), self.prev2_act))
        self.q_tgt_prev.copy_(torch.where(m2, q_sp_j, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m2, q_sp_j, self.q_tgt_new))
        self.ctrl.copy_(torch.where(m2, q_sp_j, self.ctrl))
        self.prev_force.copy_(torch.where(m2, torch.zeros_like(self.prev_force), self.prev_force))
        self.prev_qd.copy_(torch.where(m2, new_qvel[:, 6:45], self.prev_qd))
        self.prev_vz.copy_(torch.where(m1, torch.zeros_like(self.prev_vz), self.prev_vz))
        self.xfrc.copy_(torch.where(m3, torch.zeros_like(self.xfrc), self.xfrc))

        self.cmd_vx.copy_(torch.where(m1, sp_vx, self.cmd_vx))
        self.cmd_vx_tgt.copy_(torch.where(m1, new_vx, self.cmd_vx_tgt))
        self.cmd_vy.copy_(torch.where(m1, sp_vy, self.cmd_vy))
        self.cmd_vy_tgt.copy_(torch.where(m1, new_vy, self.cmd_vy_tgt))
        self.cmd_ax.copy_(torch.where(m1, torch.zeros_like(self.cmd_ax), self.cmd_ax))
        self.turn_rate.copy_(torch.where(m1, new_tr, self.turn_rate))
        self.cmd_wz.copy_(torch.where(m1, new_tr, self.cmd_wz))
        self.target_yaw.copy_(torch.where(m1, yaw, self.target_yaw))
        self.cmd_timer.copy_(torch.where(m1, torch.randint(55, 130, (n,), device=self.device), self.cmd_timer))
        self.strength_scale.copy_(torch.where(m1, new_s, self.strength_scale))
        self.step_buf.copy_(torch.where(m1, torch.zeros_like(self.step_buf), self.step_buf))
        self.push_timer.copy_(torch.where(m1, torch.zeros_like(self.push_timer), self.push_timer))
        self.push_cd.copy_(torch.where(m1, torch.randint(60, 145, (n,), device=self.device), self.push_cd))
        self.diag_jump_peak_rz.copy_(torch.where(m1, torch.zeros_like(self.diag_jump_peak_rz), self.diag_jump_peak_rz))
        self.diag_slide_min_rz.copy_(torch.where(m1, torch.ones_like(self.diag_slide_min_rz), self.diag_slide_min_rz))

    def _pre_physics(self):
        act = torch.clamp(self._act_in, -1.0, 1.0)
        q_cur = self.qpos[:, 7:46]
        ppos = self.qpos[:, 0:3]

        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        yaw_pre = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy_p, sy_p = torch.cos(yaw_pre), torch.sin(yaw_pre)
        z_base, _, _, z_close, z_near, z_far, slope, ceil_c, obs_h = self._sense_world_gpu(ppos, cy_p, sy_p)
        rz_rel_pre = ppos[:, 2] - z_base

        # 1. Dynamic Command Resampling (rapid starts/stops, sharp cuts, banked circles!)
        self.cmd_timer.sub_(1)
        resamp = (self.cmd_timer <= 0) & (self.env_role == 0) & (self.skill_mode == 0)
        u = torch.rand(self.n_envs, device=self.device)
        nxt_vx = torch.where(u < 0.14, torch.zeros_like(u),
                 torch.where(u < 0.36, 0.85 + torch.rand(self.n_envs, device=self.device) * 0.90,
                 torch.where(u < 0.60, 1.80 + torch.rand(self.n_envs, device=self.device) * 1.15,
                 torch.where(u < 0.84, 2.95 + torch.rand(self.n_envs, device=self.device) * 1.45,
                 torch.where(u < 0.92, -(0.65 + torch.rand(self.n_envs, device=self.device) * 0.50), torch.zeros_like(u))))))
        nxt_vy = torch.where(u >= 0.92,
                             torch.where(torch.rand(self.n_envs, device=self.device) < 0.5, 1.0, -1.0) * (0.75 + torch.rand(self.n_envs, device=self.device) * 0.55),
                             torch.zeros_like(u))
        nxt_tr = torch.where(torch.rand(self.n_envs, device=self.device) < 0.60,
                             (torch.rand(self.n_envs, device=self.device) * 2.0 - 1.0) * 1.50,
                             torch.zeros_like(u))
        self.cmd_vx_tgt.copy_(torch.where(resamp, nxt_vx, self.cmd_vx_tgt))
        self.cmd_vy_tgt.copy_(torch.where(resamp, nxt_vy, self.cmd_vy_tgt))
        self.turn_rate.copy_(torch.where(resamp, nxt_tr, self.turn_rate))
        self.cmd_timer.copy_(torch.where(resamp, torch.randint(55, 130, (self.n_envs,), device=self.device), self.cmd_timer))

        prev_vx = self.cmd_vx.clone()
        # Crisp athletic acceleration rate (~3.8 m/s^2 = 0.076 m/s per 20ms step!)
        dvx = torch.clamp(self.cmd_vx_tgt - self.cmd_vx, -0.09, 0.076)
        self.cmd_vx.add_(torch.where(self.skill_mode == 0, dvx, torch.zeros_like(dvx)))
        dvy = torch.clamp(self.cmd_vy_tgt - self.cmd_vy, -0.07, 0.07)
        self.cmd_vy.add_(torch.where(self.skill_mode == 0, dvy, torch.zeros_like(dvy)))
        self.cmd_ax.copy_(torch.clamp((self.cmd_vx - prev_vx) / 0.02, -5.0, 5.0))

        # Keep yaw locked during jump & slide; turn smoothly during locomotion
        tr_eff = torch.where(self.skill_mode == 0, self.turn_rate, torch.zeros_like(self.turn_rate))
        self.target_yaw.copy_(wrap_pi_gpu(self.target_yaw + tr_eff * 0.02))
        dyaw_pre = wrap_pi_gpu(self.target_yaw - yaw_pre)
        self.cmd_wz.copy_(torch.clamp(dyaw_pre * 2.2, -1.75, 1.75))

        # 2. Automatic Skill State Machine (0=LOCO, 1=JUMP, 2=SLIDE) across curriculum + physical obstacles!
        self.skill_cd.copy_(torch.clamp(self.skill_cd - 1, min=0))
        self.post_slide_grace.copy_(torch.clamp(self.post_slide_grace - 1, min=0))
        self.post_jump_grace.copy_(torch.clamp(self.post_jump_grace - 1, min=0))

        in_skill = self.skill_mode > 0
        self.skill_step.copy_(torch.where(in_skill, self.skill_step + 1, self.skill_step))
        skill_done = in_skill & (self.skill_step >= self.skill_dur)
        was_slide = skill_done & (self.skill_mode == 2)
        was_jump = skill_done & (self.skill_mode == 1)
        self.post_slide_grace.copy_(torch.where(was_slide, torch.full_like(self.post_slide_grace, 24), self.post_slide_grace))
        self.post_jump_grace.copy_(torch.where(was_jump, torch.full_like(self.post_jump_grace, 18), self.post_jump_grace))
        self.skill_mode.copy_(torch.where(skill_done, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(skill_done, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_cd.copy_(torch.where(skill_done, torch.randint(32, 65, (self.n_envs,), device=self.device), self.skill_cd))

        # Trigger new skills cleanly when upright, ready, AND foot planted on ground (matches C++20 footPlantedV3 1:1!)
        lf_z_pre = self.xpos[:, self.l_foot_bid, 2] - z_base
        rf_z_pre = self.xpos[:, self.r_foot_bid, 2] - z_base
        foot_planted_pre = torch.minimum(lf_z_pre, rf_z_pre) < 0.11
        can_trig = (self.skill_mode == 0) & (self.skill_cd == 0) & (rz_rel_pre > 0.72) & (up_w[:, 2] > 0.80) & foot_planted_pre
        # Role 1: freeform jump | Role 3: jump approaching hurdle (x in 2.3..3.4) or vault box (x in 12.5..13.7)!
        pk_near_jump = (self.env_role == 3) & (((ppos[:, 0] >= 2.25) & (ppos[:, 0] <= 3.45)) | ((ppos[:, 0] >= 12.45) & (ppos[:, 0] <= 13.70)))
        trig_jump = can_trig & ((self.env_role == 1) | pk_near_jump) & (self.cmd_vx > 1.0)
        # Role 2: freeform slide | Role 3: slide approaching 1.34m overhead beam (x in 6.9..8.1)!
        pk_near_slide = (self.env_role == 3) & (ppos[:, 0] >= 6.95) & (ppos[:, 0] <= 8.15)
        trig_slide = can_trig & (~trig_jump) & ((self.env_role == 2) | pk_near_slide) & (self.cmd_vx > 2.4)

        self.skill_mode.copy_(torch.where(trig_jump, torch.ones_like(self.skill_mode),
                              torch.where(trig_slide, torch.full_like(self.skill_mode, 2), self.skill_mode)))
        self.skill_step.copy_(torch.where(trig_jump | trig_slide, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_dur.copy_(torch.where(trig_jump, torch.full_like(self.skill_dur, JUMP_DUR_STEPS),
                             torch.where(trig_slide, torch.full_like(self.skill_dur, SLIDE_DUR_STEPS), self.skill_dur)))
        self.slide_cleared_low.copy_(torch.where(trig_slide, torch.zeros_like(self.slide_cleared_low), self.slide_cleared_low))
        self.jump_cleared_high.copy_(torch.where(trig_jump, torch.zeros_like(self.jump_cleared_high), self.jump_cleared_high))

        # 3. Advance Procedural Gait Phase & Evaluate Pure Procedural-IK Athletic Prior (+ exact qd_ref)!
        v_cmd_mag = torch.hypot(self.cmd_vx, self.cmd_vy)
        is_piv = (v_cmd_mag < 0.16) & (torch.abs(self.cmd_wz) > 0.28)
        cad = procedural_cadence_gpu(torch.where(is_piv, torch.full_like(v_cmd_mag, 0.70), v_cmd_mag))
        self.phase.copy_(torch.remainder(self.phase + cad * 0.02, 1.0))

        skill_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        skill_du_dt = 1.0 / torch.clamp(self.skill_dur.float() * 0.02, min=0.2)

        q_r, qd_r, rz_r, pt_r, rl_r = eval_procedural_prior_with_vel_gpu(
            self.cmd_vx, self.cmd_vy, self.cmd_wz, self.cmd_ax, slope,
            self.phase, self.skill_mode, skill_u, skill_du_dt,
            self.jnt_min, self.jnt_max,
        )
        self.q_ref.copy_(q_r)
        self.qd_ref.copy_(qd_r)
        self.rz_ref.copy_(rz_r)
        self.pitch_ref.copy_(pt_r)
        self.roll_ref.copy_(rl_r)

        # 4. Unlocked Residual PD-Target Control + Velocity Feedforward + Concentric Torque Headroom (ZERO Pelvis Root Forces!)
        self.act_filt.copy_(self.act_filt + self.alpha_vec * (act - self.act_filt))
        q_ff = self.q_ref + self.vel_lead_t * self.qd_ref
        q_des = torch.clamp(q_ff + self.act_scale * self.act_filt, self.ctrl_min, self.ctrl_max)
        q_eff = torch.clamp(q_cur + (q_des - q_cur) * self.strength_scale.unsqueeze(-1), self.ctrl_min, self.ctrl_max)
        self.q_tgt_new.copy_(q_eff)

        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        self.prev_vz.copy_(self.qvel[:, 2])

        # STRICT ZERO-ROOT-FORCE GUARANTEE: xfrc[:, pelvis, :] == 0 ALWAYS! Only occasional thorax shoves in LOCO!
        self.xfrc.zero_()
        if not self.eval_mode:
            self.push_cd.sub_(1)
            trig_p = (self.push_cd <= 0) & (self.skill_mode == 0) & (self.env_role == 0) & (torch.rand(self.n_envs, device=self.device) < 0.08) & (rz_rel_pre > 0.72)
            ang = torch.rand(self.n_envs, device=self.device) * (2.0 * math.pi)
            mag = 105.0 + torch.rand(self.n_envs, device=self.device) * 140.0
            new_pv = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), torch.full_like(mag, 15.0)], dim=-1)
            self.push_vec.copy_(torch.where(trig_p.unsqueeze(-1), new_pv, self.push_vec))
            self.push_timer.copy_(torch.where(trig_p, torch.full_like(self.push_timer, 3), self.push_timer))
            self.push_cd.copy_(torch.where(self.push_cd <= 0, torch.randint(75, 160, (self.n_envs,), device=self.device), self.push_cd))
            active_p = self.push_timer > 0
            self.xfrc[:, self.thorax_id, 0:3].copy_(torch.where(active_p.unsqueeze(-1), self.push_vec, self.xfrc[:, self.thorax_id, 0:3]))
            self.push_timer.copy_(torch.clamp(self.push_timer - 1, min=0))

    def _post_physics(self):
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)
        obs = self._compute_obs()

        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, _, _, _, _, ceil_c, _ = self._sense_world_gpu(ppos, cy, sy)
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
        hd_p = self.xpos[:, self.head_id, :]
        head_z_rel = hd_p[:, 2] - z_base
        min_foot_z = torch.minimum(lf_p[:, 2] - z_l, rf_p[:, 2] - z_r)

        is_loco = self.skill_mode == 0
        is_jump = self.skill_mode == 1
        is_slide = self.skill_mode == 2
        in_grace = self.post_slide_grace > 0
        in_j_grace = self.post_jump_grace > 0
        skill_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)

        # Update jump/slide diagnostics
        self.diag_jump_peak_rz.copy_(torch.where(is_jump, torch.maximum(self.diag_jump_peak_rz, rz_rel), self.diag_jump_peak_rz))
        self.diag_slide_min_rz.copy_(torch.where(is_slide & (skill_u > 0.15) & (skill_u < 0.70), torch.minimum(self.diag_slide_min_rz, rz_rel), self.diag_slide_min_rz))

        # =====================================================================
        # 1. PROCEDURAL-IK STRUCTURAL GUIDANCE + V3.5 SOBER ATHLETE POSTURE
        # =====================================================================
        dq_low = q_j[:, 25:39] - self.q_ref[:, 25:39]
        dq_up = q_j[:, 0:25] - self.q_ref[:, 0:25]
        r_q_low = 1.65 * torch.exp(-0.52 * torch.sum(dq_low ** 2, dim=-1))
        r_q_up = 2.15 * torch.exp(-1.35 * torch.sum(dq_up ** 2, dim=-1))
        r_rz = 1.35 * torch.exp(-26.0 * (rz_rel - self.rz_ref) ** 2)

        # Pelvis, thorax & head orientation tracking (sober upright posture in LOCO/JUMP; reclined chest in SLIDE!)
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        up_lat = -sy * up_w[:, 0] + cy * up_w[:, 1]
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.12))
        pel_roll = torch.atan2(up_lat, torch.clamp(up_z, min=0.12))
        # Exact joint signs: +q[0,3,6,9] -> +pitch (fwd), +q[1,4,7] -> -roll
        th_pitch = pel_pitch + q_j[:, 0] + q_j[:, 3]
        th_roll = pel_roll - q_j[:, 1] - q_j[:, 4]
        hd_pitch = th_pitch + q_j[:, 6] + q_j[:, 9]
        hd_roll = th_roll - q_j[:, 7]

        k_pt = torch.where(is_slide, torch.full_like(up_z, 14.0), torch.full_like(up_z, 22.0))
        k_rl = torch.where(is_slide, torch.full_like(up_z, 26.0), torch.full_like(up_z, 34.0))
        r_rot = 2.25 * torch.exp(-k_pt * (pel_pitch - self.pitch_ref) ** 2 - k_rl * (pel_roll - self.roll_ref) ** 2)
        th_pitch_tgt = self.pitch_ref + self.q_ref[:, 0] + self.q_ref[:, 3]
        r_thorax = 1.65 * torch.exp(-20.0 * (th_pitch - th_pitch_tgt) ** 2 - 38.0 * (th_roll - self.roll_ref) ** 2)
        r_head_dir = 1.95 * torch.exp(-7.5 * (dyaw ** 2))

        # Crisp vestibular gaze horizon (level sober head looking ahead during LOCO, JUMP & SLIDE!)
        r_gaze = 1.65 * torch.exp(-32.0 * (hd_pitch ** 2) - 42.0 * (hd_roll ** 2))

        # =====================================================================
        # 2. TASK-SPACE VELOCITY, REAL 0N JUMP PHYSICS & REAL 0N GROUNDED SLIDE PHYSICS!
        # =====================================================================
        v_cmd_mag = torch.hypot(self.cmd_vx, self.cmd_vy)
        v_err2 = (v_fwd_t - self.cmd_vx) ** 2 + 4.00 * (v_lat_t - self.cmd_vy) ** 2
        r_vel_loco = (3.40 * torch.exp(-0.95 * v_err2) + 2.40 * torch.exp(-3.60 * v_err2))
        r_wz_loco = 1.35 * torch.exp(-3.2 * ((wz - self.cmd_wz) ** 2))

        # REAL 0N/0Nm UPRIGHT ATHLETIC JUMP REWARD (high apex gate + upright gate + crisp gymnast stick-the-landing!):
        j_crouch = is_jump & (skill_u >= 0.02) & (skill_u <= 0.20)
        j_push = is_jump & (skill_u >= 0.14) & (skill_u <= 0.38)
        j_air = is_jump & (skill_u >= 0.26) & (skill_u <= 0.78)
        j_land = is_jump & (skill_u > 0.78)
        j_up_gate = torch.clamp((up_z - 0.65) / 0.28, 0.0, 1.0)
        hit_j_high = j_air & (rz_rel > 1.24) & (min_foot_z > 0.48) & (up_z > 0.72)
        self.jump_cleared_high.copy_(torch.where(hit_j_high, torch.ones_like(self.jump_cleared_high), self.jump_cleared_high))
        r_j_cr = 4.20 * j_crouch.float() * j_up_gate * torch.exp(-34.0 * (rz_rel - 0.72) ** 2)
        r_j_push = 9.00 * j_push.float() * j_up_gate * torch.clamp(self.qvel[:, 2] / 3.4, -0.2, 1.50)
        r_j_apex = j_air.float() * (
            j_up_gate * (
                10.50 * torch.clamp((rz_rel - 0.94) / 0.44, 0.0, 1.50)
                + 8.20 * torch.clamp((min_foot_z - 0.12) / 0.65, 0.0, 1.40)
                + 2.80 * torch.exp(-0.8 * (v_fwd_t - self.cmd_vx) ** 2)
            )
            - 4.50 * torch.clamp(pel_pitch - 0.34, min=0.0)
        )
        r_j_land = (j_land | in_j_grace).float() * (0.25 + 0.75 * self.jump_cleared_high) * (
            7.80 * torch.exp(-18.0 * (rz_rel - 0.90) ** 2) * (up_z > 0.84).float()
            + 4.40 * torch.exp(-0.9 * (v_fwd_t - self.cmd_vx) ** 2)
            + 4.20 * torch.exp(-24.0 * (th_pitch - 0.14) ** 2 - 36.0 * (th_roll ** 2)) * (head_z_rel > 1.32).float()
            - 7.50 * torch.clamp(1.24 - head_z_rel, min=0.0)
        )
        r_jump_task = r_j_cr + r_j_push + r_j_apex + r_j_land

        # REAL 0N/0Nm HIGH-SPEED PARKOUR LOW-DUCK SPRINT-SKIM + CRISP POP-UP (30-38cm clear under 1.34m beam at FULL SPEED!):
        s_glide = is_slide & (skill_u >= 0.14) & (skill_u <= 0.74)
        s_stand = (is_slide & (skill_u > 0.74)) | in_grace
        hit_s_low = s_glide & (head_z_rel < 1.08) & (head_z_rel > 0.70) & (rz_rel < 0.74) & (up_z > 0.65)
        self.slide_cleared_low.copy_(torch.where(hit_s_low, torch.ones_like(self.slide_cleared_low), self.slide_cleared_low))
        s_up_ok = (head_z_rel > 0.70).float() * (up_z > 0.62).float()
        s_low_gate = torch.clamp((1.16 - head_z_rel) / 0.14, 0.0, 1.0)
        r_s_glide = s_glide.float() * (
            s_up_ok * s_low_gate * (
                12.00 * torch.exp(-22.0 * (head_z_rel - 0.98) ** 2)             # crisp low head ~0.98m (36cm clear under 1.34m beam!)
                + 8.50 * torch.exp(-22.0 * (rz_rel - 0.64) ** 2)                # balanced deep-crouch pelvis (~0.64m) over sprinting feet!
                + 7.50 * torch.exp(-0.85 * (v_fwd_t - self.cmd_vx) ** 2 - 4.0 * (v_lat_t ** 2))  # full sprint speed maintained!
                + 3.20 * torch.exp(-12.0 * (pel_pitch - 0.36) ** 2 - 30.0 * (th_roll ** 2))      # athletic forward lean, zero side sway!
            )
            - 16.00 * torch.clamp(head_z_rel - 1.08, min=0.0)                   # hard virtual-beam clearance guard (head MUST stay < 1.08m!)
            - 9.00 * torch.clamp(0.72 - head_z_rel, min=0.0)                    # hard anti-faceplant guard!
        )
        r_s_stand = s_stand.float() * self.slide_cleared_low * (
            10.00 * torch.exp(-18.0 * (rz_rel - 0.92) ** 2) * (up_z > 0.85).float()
            + 5.50 * torch.exp(-0.85 * (v_fwd_t - torch.clamp(self.cmd_vx, min=2.6)) ** 2 - 3.5 * (v_lat_t ** 2))
            + 4.00 * (head_z_rel > 1.34).float() * torch.exp(-24.0 * (th_roll ** 2))
        )
        # Penalty if head gets close to overhead beam while ducking under portal!
        beam_pen = -8.0 * (ceil_c < 1.8).float() * torch.clamp(head_z_rel - (ceil_c - 0.24), min=0.0)
        r_slide_task = r_s_glide + r_s_stand + beam_pen

        # Combine task rewards cleanly by active mode (keep post-jump & post-slide recovery bonus active in LOCO!)
        vel_gate = torch.where(is_loco & (v_cmd_mag > 0.28) & (~in_grace) & (~in_j_grace), 0.22 + 0.78 * torch.exp(-0.65 * v_err2), torch.ones_like(up_z))
        r_task = torch.where(
            is_loco,
            r_vel_loco + r_wz_loco + r_j_land * in_j_grace.float() + r_s_stand * in_grace.float(),
            torch.where(is_jump, r_jump_task, r_slide_task),
        )

        # Course progress rewards on Parkour Strip & Stair Strip
        is_pk_env = self.env_role == 3
        is_st_env = self.env_role == 4
        r_course = (
            is_pk_env.float() * (1.80 * torch.clamp(v_fwd_t / 3.6, -0.2, 1.2) + 1.20 * torch.exp(-12.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2))
            + is_st_env.float() * (2.20 * torch.clamp(ppos[:, 0] / 8.5, 0.0, 1.0) * (up_z > 0.78).float() + 1.50 * torch.exp(-16.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2))
        )

        # =====================================================================
        # 3. TRUE BIOMECHANICAL OPTIMALITY (What Makes Zero-Mocap Look Organic & Human!)
        # =====================================================================
        # (A) Zero-slip stance foot traction (LOCO only!)
        lf_vxy2 = torch.sum(((lf_p[:, 0:2] - self.prev_lf_xy) / 0.02) ** 2, dim=-1)
        rf_vxy2 = torch.sum(((rf_p[:, 0:2] - self.prev_rf_xy) / 0.02) ** 2, dim=-1)
        lf_on = ((lf_p[:, 2] - z_l) < 0.090).float()
        rf_on = ((rf_p[:, 2] - z_r) < 0.090).float()
        valid_sm = (self.step_buf > 2).float()
        r_slip = -0.52 * valid_sm * is_loco.float() * (lf_on * torch.clamp(lf_vxy2, max=4.0) + rf_on * torch.clamp(rf_vxy2, max=4.0))

        # Release torque-rate / effort damping by 80% during explosive jump push-off & slide dive/stand-up so muscles can fire at 100%!
        explosive_phase = j_push | (is_slide & ((skill_u < 0.20) | (skill_u > 0.64)))
        sm_scale = torch.where(explosive_phase, torch.full_like(up_z, 0.20), torch.ones_like(up_z))

        # (B) Minimum Metabolic Effort (squared torque + mechanical work) -> eliminates stiff robotic co-contraction!
        tau_norm2 = torch.mean((self.act_force / self.gear_t) ** 2, dim=-1)
        mech_pow = torch.mean(torch.abs(self.act_force * qd_j) / (self.gear_t * 6.0), dim=-1)
        r_metab = valid_sm * sm_scale * (-0.32 * tau_norm2 - 0.14 * mech_pow)

        # (C) Minimum Joint Jerk & Torque-Rate -> butter-smooth human kinematics!
        act_cur = torch.clamp(self._act_in, -1.0, 1.0)
        d1_act = torch.mean((act_cur - self.prev_act) ** 2, dim=-1)
        d2_act = torch.mean((act_cur - 2.0 * self.prev_act + self.prev2_act) ** 2, dim=-1)
        dtau = torch.mean(((self.act_force - self.prev_force) / self.gear_t) ** 2, dim=-1)
        qdd_norm = torch.mean(((qd_j - self.prev_qd) / 16.0) ** 2, dim=-1)
        r_smooth = valid_sm * sm_scale * (-2.50 * d1_act - 5.00 * d2_act - 6.80 * dtau - 1.05 * qdd_norm)

        # (D) Soft Eccentric Impact Absorption (active on BOTH flat LOCO AND jump landings -> sticks landings with zero stumble!)
        dvz_shock = torch.clamp((self.qvel[:, 2] - self.prev_vz) - 1.6, min=0.0)
        r_impact = -0.42 * valid_sm * ((~is_jump) | j_land).float() * (dvz_shock ** 2)

        # (E) V3.5 Sober Athlete Angular-Velocity Stillness & Anti-Drunk Poise!
        wx_loc = cy * self.qvel[:, 3] + sy * self.qvel[:, 4]
        wy_loc = -sy * self.qvel[:, 3] + cy * self.qvel[:, 4]
        loco_sober = (is_loco | j_land) & (~in_grace)
        w_rp2 = torch.clamp(wx_loc ** 2 + wy_loc ** 2, max=16.0)
        qd_spine2 = torch.clamp(torch.mean(qd_j[:, 0:11] ** 2, dim=-1), max=25.0)
        r_sober = valid_sm * loco_sober.float() * (-0.95 * w_rp2 - 0.14 * qd_spine2)

        lat_sep = -sy * (lf_p[:, 0] - rf_p[:, 0]) + cy * (lf_p[:, 1] - rf_p[:, 1])
        is_straight = is_loco & (~in_grace) & (torch.abs(self.cmd_vy) < 0.25) & (torch.abs(self.turn_rate) < 0.15)
        r_poise = (
            -9.5 * is_straight.float() * torch.clamp(torch.clamp(0.13 - lat_sep, min=0.0) ** 2, max=0.08)
            - 2.8 * is_straight.float() * torch.clamp(pel_roll ** 2, max=0.20)
            - 3.2 * is_loco.float() * (~in_grace).float() * torch.clamp(torch.clamp(-th_pitch, min=0.0) ** 2, max=0.25)
            + 1.8 * (is_loco & (v_cmd_mag < 0.15) & (torch.abs(self.cmd_wz) < 0.15)).float()
              * torch.exp(-14.0 * (v_fwd_t ** 2 + v_lat_t ** 2) - 55.0 * (th_roll ** 2))
        )

        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act_cur)
        self.prev_force.copy_(self.act_force)
        self.prev_qd.copy_(qd_j)

        r_form = vel_gate * (r_q_low + r_q_up + r_rz + r_rot + r_thorax + r_gaze + 0.45)
        reward = 0.24 * (r_form + r_task + r_head_dir + r_course + r_slip + r_metab + r_smooth + r_impact + r_sober + r_poise)

        # Mode-aware termination (allows athletic low floor-skimming slide rz~0.34m, head~0.90m, TERMINATES floor-slams immediately!)
        bad_num = torch.isnan(self.qpos).any(dim=-1) | torch.isnan(self.qvel).any(dim=-1) | (rz_rel > 2.6)
        slide_safe = is_slide | in_grace
        fallen_loco = (~slide_safe) & ((rz_rel < 0.44) | (up_z < 0.42))
        fallen_slide = slide_safe & ((head_z_rel < 0.56) | (up_z < 0.50) | (rz_rel < 0.38))
        fallen = fallen_loco | fallen_slide | bad_num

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

    def step(self, actions: torch.Tensor):
        self._act_in.copy_(actions)
        self._pre_graph.replay()
        torch.cuda.synchronize()
        for g in self.step_graphs:
            wp.capture_launch(g)
        wp.synchronize()
        self._post_graph.replay()
        return self.obs_buf, self._rew_buf, self._done_buf
