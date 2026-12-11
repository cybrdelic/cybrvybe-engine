"""
Option B Step 2A — Real-Time 0.0 N / 0.0 Nm Layer 1 GPU Active-Ragdoll Environment + 2nd-Order Inertializer.

100% CUDA-Graphed 2,048-Env MuJoCo-Warp Physics (`humanoid_torque_fluid.xml`, ZERO pelvis root forces ALWAYS!):
  - Warm-starts BIT-FOR-BIT cleanly from gold 79.7M `cc0_zero_root_v2_6b.pt` (`192 -> 197` obs_dim)!
  - Covers ALL 13 Layer 1 AAA Game Skills:
      Cyclic: Idle, Walk, Jog, Sprint, Strafe L/R, Backpedal, Pivot, Physical Stairs UP/DN, Stealth Crouch-Walk
      One-Shot Mid-Stride Parkour: Forward Low-Duck (0.90s), Split-Stride Vault Leap (0.85s), Power-Slide (1.00s)
      Upper-Body Masked Weapon Overlay (3.2 kg cantilevered firearm + burst recoil impulses!)
  - Exact Unreal-style 2nd-order critically-damped Inertializer (`tau = 0.065 s`, ~0.14 s C1 blend, ZERO steady-state lag!)
    ensuring buttery, momentum-preserving transitions on ANY mid-stride state interrupt!
"""

import math
import os
import sys
from pathlib import Path
import numpy as np
import mujoco
import torch
import warp as wp
import mujoco_warp as mjw

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
PY_ROOT = TRAIN_DIR.parent / "python"
CYBR_ASSETS = TRAIN_DIR.parent / "assets"
for p in (str(TRAIN_DIR), str(PY_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cybr_motion.motion_priors import JOINT_NAMES
from build_fluid_torque_xml import OUT_FLUID_XML, build_fluid_torque_xml
from cc0_gpu_env import (
    ACT_DIM,
    AMP_DOF_IDX,
    AMP_HIST_LEN,
    AMP_KEY_BODIES,
    AMP_RICH_DIM,
    AMP_WINDOW_DIM,
    CC0_OBS_DIM,
    CC0BlendSpaceGPU,
    _lerp_ctrl_kernel,
    eval_stair_strip_z_gpu,
    get_cc0_act_scale,
    get_cc0_alpha_vec,
    quat_to_rot_cols_gpu,
    wrap_pi_gpu,
)

LAYER1_REFS_NPZ = str(CYBR_ASSETS / "option_b_layer1_refs.npz")
LAYER1_OBS_DIM = CC0_OBS_DIM + 5  # 192 core + 5 [is_crouch, is_duck, is_jump, is_slide, skill_u] = 197

# Skill IDs
SK_LOCO   = 0
SK_DUCK   = 1  # 0.90 s = 45 steps @ 50 Hz
SK_JUMP   = 2  # 0.85 s = 43 steps @ 50 Hz
SK_SLIDE  = 3  # 1.00 s = 50 steps @ 50 Hz
SK_CROUCH = 4  # cyclic stealth crouch-walk

SKILL_STEPS = {SK_DUCK: 45, SK_JUMP: 43, SK_SLIDE: 50}


def get_layer1_act_scale() -> np.ndarray:
    """Exact bit-for-bit match to gold 79.7M cc0_zero_root_v2_6b.pt during base locomotion."""
    return get_cc0_act_scale().copy()


def get_layer1_skill_act_scale() -> np.ndarray:
    """Extra spine/arm/leg authority active ONLY during Crouch/Duck/Vault/Slide (zero effect on base walk/sprint!)."""
    sc = get_cc0_act_scale().copy()
    sc[0] = 0.24; sc[3] = 0.20
    sc[11] = 0.24; sc[18] = 0.24; sc[14] = 0.24; sc[21] = 0.24
    sc[25] = 0.78; sc[28] = 0.78; sc[29] = 0.72
    sc[32] = 0.78; sc[35] = 0.78; sc[36] = 0.72
    return sc


class Layer1SkillLibGPU:
    """GPU lookup table for baked approved V4.1 Layer 1 skills (`crouch`, `duck`, `jump`, `slide`)."""

    def __init__(self, device: torch.device, npz_path: str = LAYER1_REFS_NPZ):
        assert os.path.exists(npz_path), f"Missing Layer 1 refs: {npz_path} (run bake_layer1_v41_refs.py)"
        z = np.load(npz_path, allow_pickle=True)
        self.device = device
        names = ("crouch", "duck", "jump", "slide")  # indices 0, 1, 2, 3
        self.q = torch.from_numpy(np.stack([z[f"{n}_q"] for n in names], axis=0).astype(np.float32)).to(device)
        self.qd = torch.from_numpy(np.stack([z[f"{n}_qd"] for n in names], axis=0).astype(np.float32)).to(device)
        self.rz = torch.from_numpy(np.stack([z[f"{n}_rz"] for n in names], axis=0).astype(np.float32)).to(device)
        self.pitch = torch.from_numpy(np.stack([z[f"{n}_pitch"] for n in names], axis=0).astype(np.float32)).to(device)
        self.roll = torch.from_numpy(np.stack([z[f"{n}_roll"] for n in names], axis=0).astype(np.float32)).to(device)
        self.ee = torch.from_numpy(np.stack([z[f"{n}_ee"] for n in names], axis=0).astype(np.float32)).to(device)
        self.n_frames = int(self.q.shape[1])
        self.crouch_cad = float(z["crouch_meta"][1])

    def sample(self, idx: torch.Tensor, u: torch.Tensor, cyclic_mask: torch.Tensor):
        """Sample `[N]` skills at normalized phase/progress `u in [0, 1]`."""
        u_c = torch.where(cyclic_mask, torch.remainder(u, 1.0) * float(self.n_frames), torch.clamp(u, 0.0, 1.0) * float(self.n_frames - 1))
        f0 = torch.floor(u_c).long()
        f1 = torch.where(cyclic_mask, (f0 + 1) % self.n_frames, torch.clamp(f0 + 1, max=self.n_frames - 1))
        f0 = torch.where(cyclic_mask, f0 % self.n_frames, torch.clamp(f0, max=self.n_frames - 1))
        wf = u_c - torch.floor(u_c)

        def _lerp(tbl: torch.Tensor) -> torch.Tensor:
            wf_e = wf.unsqueeze(-1) if tbl.ndim == 3 else wf
            return (1.0 - wf_e) * tbl[idx, f0] + wf_e * tbl[idx, f1]

        return _lerp(self.q), _lerp(self.qd), _lerp(self.rz), _lerp(self.pitch), _lerp(self.roll), _lerp(self.ee)


class OptionBLayer1GPUEnv:
    """
    CUDA-Graphed 2,048-env Zero-Root (`0.0 N / 0.0 Nm`) GPU Active-Ragdoll Environment for Option B Step 2A.
    Includes exact 2nd-order critically-damped Inertializer across ALL 13 Layer 1 skills!
    """

    def __init__(
        self,
        n_envs: int = 2048,
        device: str = "cuda",
        eval_mode: bool = False,
        max_steps: int = 320,
        inert_tau: float = 0.065,
    ):
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.max_steps = int(max_steps)
        self.dt = 0.02
        self.inert_w = 2.0 / max(inert_tau, 0.015)
        self.inert_e = math.exp(-self.inert_w * self.dt)

        wp.init()
        wp.set_device("cuda:0")

        build_fluid_torque_xml(OUT_FLUID_XML)
        self.mj_model = mujoco.MjModel.from_xml_path(OUT_FLUID_XML)

        self.m = mjw.put_model(self.mj_model)
        if hasattr(self.m.opt, "warn_overflow"):
            self.m.opt.warn_overflow = 0
        self.d = mjw.make_data(self.mj_model, nworld=self.n_envs, nconmax=64, njmax=200)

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
        self.jnt_mid = 0.5 * (self.jnt_min + self.jnt_max)
        self.jnt_half = torch.clamp(0.5 * (self.jnt_max - self.jnt_min), min=0.1)

        f_rng = self.mj_model.actuator_forcerange
        gear_arr = 0.5 * (np.abs(f_rng[:, 0]) + np.abs(f_rng[:, 1]))
        self.gear_t = torch.tensor(np.maximum(gear_arr, 15.0), device=self.device, dtype=torch.float32)

        self.act_scale = torch.tensor(get_layer1_act_scale(), device=self.device, dtype=torch.float32)
        self.skill_act_scale = torch.tensor(get_layer1_skill_act_scale(), device=self.device, dtype=torch.float32)
        kp_arr = np.maximum(self.mj_model.actuator_gainprm[:, 0], 1.0)
        kv_arr = np.maximum(self.mj_model.dof_damping[6:45], 0.0)
        self.vel_lead_t = torch.tensor(0.65 * (kv_arr / kp_arr), device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(get_cc0_alpha_vec(), device=self.device, dtype=torch.float32)

        self.thorax_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.r_hand_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in AMP_KEY_BODIES],
            device=self.device, dtype=torch.long,
        )
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.amp_dof_idx_t = torch.tensor(AMP_DOF_IDX, device=self.device, dtype=torch.long)

        wp_up = np.zeros(25, dtype=np.float32)
        wp_up[0] = 0.095; wp_up[2] = -0.13; wp_up[3] = 0.055; wp_up[5] = -0.16
        wp_up[6] = 0.19;  wp_up[7] = -0.19; wp_up[8] = 0.26;  wp_up[9] = -0.12; wp_up[10] = 0.10
        wp_up[11] = -0.88; wp_up[12] = 0.22; wp_up[13] = -0.24; wp_up[14] = -1.22; wp_up[15] = -1.05; wp_up[16] = 0.18
        wp_up[18] = -0.62; wp_up[19] = 0.22; wp_up[20] = 0.12;  wp_up[21] = -1.62; wp_up[22] = 0.10
        self.wp_upper_pose = torch.tensor(wp_up, device=self.device, dtype=torch.float32)

        self.blend = CC0BlendSpaceGPU(self.device, npz_path=str(CYBR_ASSETS / "commercial_blendspace.npz"))
        self.skills = Layer1SkillLibGPU(self.device)

        # Rollout state buffers
        self.step_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.v_blend = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_wz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.target_yaw = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.turn_rate = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.strength_scale = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)

        # Curriculum role & Layer 1 skill state machine
        self.is_stair_env = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.spawn_y_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.is_weapon_env = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.is_parkour_env = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.parkour_role = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)  # 0=none, 1=duck, 2=jump, 3=slide
        self.skill_mode = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)    # 0..4
        self.skill_step = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_dur = torch.full((self.n_envs,), 45, device=self.device, dtype=torch.long)
        self.skill_cd = torch.randint(14, 34, (self.n_envs,), device=self.device, dtype=torch.long)
        self.skill_grace = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)   # post-skill recovery grace

        self.wp_upper_tgt = torch.zeros((self.n_envs, 25), device=self.device, dtype=torch.float32)
        self.wp_recoil_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)

        # Smoothed (inertialized) reference targets & inertializer spring offsets
        self.q_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.qd_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.rz_ref = torch.full((self.n_envs,), 0.935, device=self.device, dtype=torch.float32)
        self.pitch_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.roll_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.ee_ref = torch.zeros((self.n_envs, 15), device=self.device, dtype=torch.float32)

        self.prev_clip_id = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.inert_dq = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.inert_dv = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.inert_drz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.inert_vrz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.inert_dpit = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.inert_vpit = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev2_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_force = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_qd = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_lf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)
        self.prev_rf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)

        self.push_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.push_cd = torch.randint(60, 145, (self.n_envs,), device=self.device, dtype=torch.long)
        self.push_vec = torch.zeros((self.n_envs, 3), device=self.device, dtype=torch.float32)

        # Live telemetry accumulators (GPU -> read once per update!)
        self.m_duck_hdz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_duck_hdx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_duck_cnt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_jump_ftz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_jump_cnt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_slide_hdz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.m_slide_cnt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.obs_buf = torch.zeros((self.n_envs, LAYER1_OBS_DIM), device=self.device, dtype=torch.float32)
        self._act_in = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self._rew_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self._done_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        # Capture 4-substep 200 Hz Warp physics CUDA graph + pre/post PyTorch CUDA graphs!
        self.reset_all()
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for k in range(1, 5):
                wp.launch(
                    _lerp_ctrl_kernel,
                    dim=(self.n_envs, ACT_DIM),
                    inputs=[self.q_tgt_prev_wp, self.q_tgt_new_wp, float(0.25 * k), self.d.ctrl],
                )
                mjw.step(self.m, self.d)
        self.step_graph = cap.graph

        self.reset_all()
        for _ in range(3):
            self._pre_physics()
            wp.capture_launch(self.step_graph)
            self._post_physics()
        torch.cuda.synchronize()
        self._pre_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._pre_graph):
            self._pre_physics()
        self._post_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._post_graph):
            self._post_physics()
        self.reset_all()

    def _sense_terrain_gpu(self, ppos: torch.Tensor, cy: torch.Tensor, sy: torch.Tensor):
        px, py = ppos[:, 0], ppos[:, 1]
        z_p = eval_stair_strip_z_gpu(px, py)
        lf = self.xpos[:, self.l_foot_bid, :]
        rf = self.xpos[:, self.r_foot_bid, :]
        z_l = eval_stair_strip_z_gpu(lf[:, 0], lf[:, 1])
        z_r = eval_stair_strip_z_gpu(rf[:, 0], rf[:, 1])
        z_close = eval_stair_strip_z_gpu(px + 0.32 * cy, py + 0.32 * sy)
        z_near  = eval_stair_strip_z_gpu(px + 0.64 * cy, py + 0.64 * sy)
        z_far   = eval_stair_strip_z_gpu(px + 1.00 * cy, py + 1.00 * sy)
        z_back  = eval_stair_strip_z_gpu(px - 0.30 * cy, py - 0.30 * sy)
        z_base = torch.maximum(z_p, 0.5 * (z_l + z_r))
        slope = torch.clamp((z_near - z_back) / 0.94, -0.6, 0.6)
        return z_base, z_l, z_r, z_close, z_near, z_far, slope

    def _compute_state(self, use_ref_ee: bool = False) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        quat = self.qpos[:, 3:7]
        v_w = self.qvel[:, 0:3]
        w_w = self.qvel[:, 3:6]
        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]

        fwd_w, up_w = quat_to_rot_cols_gpu(quat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, z_close, z_near, z_far, slope = self._sense_terrain_gpu(ppos, cy, sy)
        rz_rel = (ppos[:, 2] - z_base).unsqueeze(-1)

        up_local = torch.stack([cy * up_w[:, 0] + sy * up_w[:, 1], -sy * up_w[:, 0] + cy * up_w[:, 1], up_w[:, 2]], dim=-1)
        v_loc = torch.stack([cy * v_w[:, 0] + sy * v_w[:, 1], -sy * v_w[:, 0] + cy * v_w[:, 1], v_w[:, 2]], dim=-1)
        w_loc = torch.stack([cy * w_w[:, 0] + sy * w_w[:, 1], -sy * w_w[:, 0] + cy * w_w[:, 1], w_w[:, 2]], dim=-1)

        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_scaled = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        if use_ref_ee:
            ee_flat = self.ee_ref
        else:
            kb_w = self.xpos[:, self.key_bid_t, :]
            dx = kb_w[:, :, 0] - ppos[:, 0:1]
            dy = kb_w[:, :, 1] - ppos[:, 1:2]
            kb_lx = cy.unsqueeze(1) * dx + sy.unsqueeze(1) * dy
            kb_ly = -sy.unsqueeze(1) * dx + cy.unsqueeze(1) * dy
            kb_lz = kb_w[:, :, 2] - z_base.unsqueeze(1)
            ee_flat = torch.stack([kb_lx, kb_ly, kb_lz], dim=-1).reshape(self.n_envs, 15)

        q_key = q_j[:, self.amp_dof_idx_t]
        q_ref_err = self.q_ref[:, self.amp_dof_idx_t] - q_key
        ee_ref_err = self.ee_ref - ee_flat

        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        bank_tgt = torch.clamp(self.cmd_vx * self.cmd_wz / 9.81, -0.30, 0.30)
        cmd = torch.stack([
            self.cmd_vx / 4.0,
            self.cmd_vy / 1.5,
            self.cmd_wz / 2.0,
            torch.cos(dyaw),
            torch.sin(dyaw),
            bank_tgt,
            torch.sin(2.0 * torch.pi * self.phase),
            torch.cos(2.0 * torch.pi * self.phase),
            self.strength_scale,
        ], dim=-1)

        terr_ctx = torch.stack([
            torch.clamp(z_l - z_base, -0.5, 0.5),
            torch.clamp(z_r - z_base, -0.5, 0.5),
            torch.clamp(z_close - z_base, -0.5, 0.5),
            torch.clamp(z_near - z_base, -0.5, 0.5),
            torch.clamp(z_far - z_base, -0.5, 0.5),
            slope,
            self.is_weapon_env.float(),
        ], dim=-1)

        # New 5-D Layer 1 Parkour & Stealth skill context [192..196] (0.0 during base locomotion -> 100% warm-start compatible!)
        sk_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        sk_ctx = torch.stack([
            (self.skill_mode == SK_CROUCH).float(),
            (self.skill_mode == SK_DUCK).float(),
            (self.skill_mode == SK_JUMP).float(),
            (self.skill_mode == SK_SLIDE).float(),
            torch.where((self.skill_mode >= SK_DUCK) & (self.skill_mode <= SK_SLIDE), sk_u, torch.zeros_like(sk_u)),
        ], dim=-1)

        obs = torch.cat([
            rz_rel, up_local, v_loc, w_loc, q_norm, qd_scaled, ee_flat,
            q_ref_err, ee_ref_err, self.act_filt, cmd, terr_ctx, sk_ctx,
        ], dim=-1)
        return torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def reset_all(self) -> torch.Tensor:
        mask = torch.ones(self.n_envs, device=self.device, dtype=torch.bool)
        self._reset_masked(mask)
        mjw.kinematics(self.m, self.d)
        wp.synchronize()
        obs = self._compute_state()
        self.obs_buf.copy_(obs)
        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        return self.obs_buf

    def _reset_masked(self, mask: torch.Tensor):
        n = self.n_envs
        m1 = mask
        m2 = mask.unsqueeze(-1)
        m3 = mask.view(n, 1, 1)

        # Balanced Step 2A Curriculum (50% base locomotion + 50% dedicated Layer 1 skills -> ZERO forgetting of walk/sprint!):
        #   16% Flat Riglet | 10% 360 Omni | 12% Physical Stairs | 12% Weapon Overlay
        #   12% Stealth Crouch | 13% Dedicated Low-Duck | 13% Dedicated Vault Jump | 12% Dedicated Power-Slide!
        role_u = torch.rand(n, device=self.device)
        new_omni    = (role_u >= 0.16) & (role_u < 0.26)
        new_stair   = (role_u >= 0.26) & (role_u < 0.38)
        new_weapon  = (role_u >= 0.38) & (role_u < 0.50)
        new_crouch  = (role_u >= 0.50) & (role_u < 0.62)
        new_duck    = (role_u >= 0.62) & (role_u < 0.75)
        new_jump    = (role_u >= 0.75) & (role_u < 0.88)
        new_slide   = (role_u >= 0.88)
        new_parkour = new_duck | new_jump | new_slide
        new_pk_role = torch.where(new_duck, torch.full((n,), SK_DUCK, device=self.device, dtype=torch.long),
                      torch.where(new_jump, torch.full((n,), SK_JUMP, device=self.device, dtype=torch.long),
                      torch.where(new_slide, torch.full((n,), SK_SLIDE, device=self.device, dtype=torch.long),
                                  torch.zeros(n, device=self.device, dtype=torch.long))))

        u = torch.rand(n, device=self.device)
        vx_flat = torch.where(u < 0.14, torch.zeros_like(u),
                  torch.where(u < 0.44, 0.90 + torch.rand(n, device=self.device) * 0.85,
                  torch.where(u < 0.74, 1.85 + torch.rand(n, device=self.device) * 1.10,
                                        3.00 + torch.rand(n, device=self.device) * 1.20)))
        uo = torch.rand(n, device=self.device)
        vx_omni = torch.where(uo < 0.35, torch.zeros_like(u), torch.where(uo < 0.68, -(0.70 + torch.rand(n, device=self.device) * 0.55), torch.zeros_like(u)))
        vy_omni = torch.where(uo < 0.35, torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0) * (0.75 + torch.rand(n, device=self.device) * 0.60), torch.zeros_like(u))
        tr_omni = torch.where(uo >= 0.68, torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0) * (0.65 + torch.rand(n, device=self.device) * 0.85), torch.zeros_like(u))

        uw = torch.rand(n, device=self.device)
        vx_wp = torch.where(uw < 0.42, 0.75 + torch.rand(n, device=self.device) * 0.80, torch.where(uw < 0.72, torch.zeros_like(u), -(0.65 + torch.rand(n, device=self.device) * 0.45)))
        vy_wp = torch.where((uw >= 0.42) & (uw < 0.72), torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0) * (0.65 + torch.rand(n, device=self.device) * 0.50), torch.zeros_like(u))
        tr_wp = torch.where(uw < 0.25, (torch.rand(n, device=self.device) * 2.0 - 1.0) * 0.85, torch.zeros_like(u))

        vx_st = 0.70 + torch.rand(n, device=self.device) * 0.26
        vx_cr = 1.20 + torch.rand(n, device=self.device) * 0.45
        vx_pk = 3.55 + torch.rand(n, device=self.device) * 0.55

        new_vx = torch.where(new_parkour, vx_pk,
                 torch.where(new_crouch, vx_cr,
                 torch.where(new_stair, vx_st,
                 torch.where(new_weapon, vx_wp,
                 torch.where(new_omni, vx_omni, vx_flat)))))
        new_vy = torch.where(new_weapon, vy_wp, torch.where(new_omni, vy_omni, torch.zeros_like(u)))
        want_tr_flat = (torch.rand(n, device=self.device) < 0.48) & (vx_flat > 0.40) & (~new_parkour) & (~new_stair) & (~new_crouch)
        new_tr = torch.where(new_weapon, tr_wp, torch.where(new_omni, tr_omni, torch.where(want_tr_flat, (torch.rand(n, device=self.device) * 2.0 - 1.0) * 1.05, torch.zeros_like(u))))

        st_dn_spawn = torch.rand(n, device=self.device) < 0.45
        sx_st = torch.where(st_dn_spawn, 4.90 + torch.rand(n, device=self.device) * 1.05, 0.70 + torch.rand(n, device=self.device) * 0.95)
        spawn_x = torch.where(new_stair, sx_st, torch.zeros(n, device=self.device))
        spawn_y = torch.where(new_stair, 48.0 + (torch.rand(n, device=self.device) - 0.5) * 14.0, torch.zeros(n, device=self.device))

        new_ph = torch.rand(n, device=self.device)
        yaw_rand = (torch.rand(n, device=self.device) * 2.0 - 1.0) * torch.pi
        yaw = torch.where(new_stair, (torch.rand(n, device=self.device) - 0.5) * 0.14, yaw_rand)
        new_s = 0.88 + torch.rand(n, device=self.device) * 0.22

        # Initial skill mode: SK_CROUCH for crouch envs, else SK_LOCO (parkour envs trigger Duck/Jump/Slide mid-sprint after 15..55 steps!)
        new_sk_mode = torch.where(new_crouch, torch.full((n,), SK_CROUCH, device=self.device, dtype=torch.long), torch.zeros(n, device=self.device, dtype=torch.long))
        spawn_spd = torch.where(new_stair | new_omni | new_weapon | new_crouch, torch.zeros_like(new_vx), torch.clamp(new_vx, min=0.0))
        q_r, qd_r, rz_r, pitch_r, ee_r, _ = self.blend.sample(spawn_spd, new_ph)

        # Use crouch pose for crouch-spawned envs
        q_cr, qd_cr, rz_cr, pt_cr, _, ee_cr = self.skills.sample(
            torch.zeros(n, device=self.device, dtype=torch.long), new_ph, torch.ones(n, device=self.device, dtype=torch.bool)
        )
        q_r = torch.where(new_crouch.unsqueeze(-1), q_cr, q_r)
        qd_r = torch.where(new_crouch.unsqueeze(-1), qd_cr, qd_r)
        rz_r = torch.where(new_crouch, rz_cr, rz_r)
        pitch_r = torch.where(new_crouch, pt_cr, pitch_r)
        ee_r = torch.where(new_crouch.unsqueeze(-1), ee_cr, ee_r)

        wp_up_rand = self.wp_upper_pose.unsqueeze(0).expand(n, -1).clone()
        aim_p_j = (torch.rand(n, device=self.device) - 0.5) * 0.24
        aim_y_j = (torch.rand(n, device=self.device) - 0.5) * 0.28
        wp_up_rand[:, 18] -= 0.75 * aim_p_j; wp_up_rand[:, 11] -= 0.70 * aim_p_j
        wp_up_rand[:, 5] += 0.35 * aim_y_j;  wp_up_rand[:, 8] += 0.40 * aim_y_j
        wp_up_rand = torch.clamp(wp_up_rand, self.jnt_min[:25], self.jnt_max[:25])

        z_sp_ground = eval_stair_strip_z_gpu(spawn_x, spawn_y)
        new_qpos = torch.zeros_like(self.qpos)
        new_qpos[:, 0] = spawn_x; new_qpos[:, 1] = spawn_y; new_qpos[:, 2] = z_sp_ground + rz_r + 0.015
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        cp, sp = torch.cos(0.5 * pitch_r), torch.sin(0.5 * pitch_r)
        new_qpos[:, 3] = cy * cp; new_qpos[:, 4] = -sy * sp; new_qpos[:, 5] = cy * sp; new_qpos[:, 6] = sy * cp
        q_sp_j = torch.clamp(q_r + torch.randn_like(q_r) * (0.0 if self.eval_mode else 0.018), self.jnt_min, self.jnt_max)
        q_sp_j[:, :25] = torch.where(new_weapon.unsqueeze(-1), wp_up_rand, q_sp_j[:, :25])
        new_qpos[:, 7:46] = q_sp_j

        new_qvel = torch.zeros_like(self.qvel)
        v0 = torch.where(new_crouch, vx_cr * 0.85, spawn_spd * 0.90)
        new_qvel[:, 0] = v0 * torch.cos(yaw); new_qvel[:, 1] = v0 * torch.sin(yaw)
        new_qvel[:, 6:45] = torch.where(new_weapon.unsqueeze(-1), torch.zeros_like(qd_r), qd_r * 0.55)

        self.qpos.copy_(torch.where(m2, new_qpos, self.qpos))
        self.qvel.copy_(torch.where(m2, new_qvel, self.qvel))

        self.is_stair_env.copy_(torch.where(m1, new_stair, self.is_stair_env))
        self.spawn_y_ref.copy_(torch.where(m1, spawn_y, self.spawn_y_ref))
        self.is_weapon_env.copy_(torch.where(m1, new_weapon, self.is_weapon_env))
        self.is_parkour_env.copy_(torch.where(m1, new_parkour, self.is_parkour_env))
        self.parkour_role.copy_(torch.where(m1, new_pk_role, self.parkour_role))
        self.skill_mode.copy_(torch.where(m1, new_sk_mode, self.skill_mode))
        self.skill_step.copy_(torch.where(m1, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_dur.copy_(torch.where(m1, torch.full_like(self.skill_dur, 45), self.skill_dur))
        self.skill_cd.copy_(torch.where(m1, torch.randint(12, 30, (n,), device=self.device), self.skill_cd))
        self.skill_grace.copy_(torch.where(m1, torch.zeros_like(self.skill_grace), self.skill_grace))

        self.wp_upper_tgt.copy_(torch.where(m2, wp_up_rand, self.wp_upper_tgt))
        self.wp_recoil_timer.copy_(torch.where(m1, torch.zeros_like(self.wp_recoil_timer), self.wp_recoil_timer))

        self.phase.copy_(torch.where(m1, new_ph, self.phase))
        self.q_ref.copy_(torch.where(m2, q_r, self.q_ref))
        self.qd_ref.copy_(torch.where(m2, qd_r, self.qd_ref))
        self.rz_ref.copy_(torch.where(m1, rz_r, self.rz_ref))
        self.pitch_ref.copy_(torch.where(m1, pitch_r, self.pitch_ref))
        self.roll_ref.copy_(torch.where(m1, torch.zeros_like(pitch_r), self.roll_ref))
        self.ee_ref.copy_(torch.where(m2, ee_r, self.ee_ref))

        # Reset inertializer spring offsets cleanly on reset!
        self.prev_clip_id.copy_(torch.where(m1, new_sk_mode, self.prev_clip_id))
        self.inert_dq.copy_(torch.where(m2, torch.zeros_like(self.inert_dq), self.inert_dq))
        self.inert_dv.copy_(torch.where(m2, torch.zeros_like(self.inert_dv), self.inert_dv))
        self.inert_drz.copy_(torch.where(m1, torch.zeros_like(self.inert_drz), self.inert_drz))
        self.inert_vrz.copy_(torch.where(m1, torch.zeros_like(self.inert_vrz), self.inert_vrz))
        self.inert_dpit.copy_(torch.where(m1, torch.zeros_like(self.inert_dpit), self.inert_dpit))
        self.inert_vpit.copy_(torch.where(m1, torch.zeros_like(self.inert_vpit), self.inert_vpit))

        self.act_filt.copy_(torch.where(m2, torch.zeros_like(self.act_filt), self.act_filt))
        self.prev_act.copy_(torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act))
        self.prev2_act.copy_(torch.where(m2, torch.zeros_like(self.prev2_act), self.prev2_act))
        self.q_tgt_prev.copy_(torch.where(m2, q_sp_j, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m2, q_sp_j, self.q_tgt_new))
        self.ctrl.copy_(torch.where(m2, q_sp_j, self.ctrl))
        self.prev_force.copy_(torch.where(m2, torch.zeros_like(self.prev_force), self.prev_force))
        self.prev_qd.copy_(torch.where(m2, new_qvel[:, 6:45], self.prev_qd))
        self.xfrc.copy_(torch.where(m3, torch.zeros_like(self.xfrc), self.xfrc))

        self.cmd_vx.copy_(torch.where(m1, torch.where(new_crouch, vx_cr, spawn_spd), self.cmd_vx))
        self.v_blend.copy_(torch.where(m1, spawn_spd, self.v_blend))
        self.cmd_vx_tgt.copy_(torch.where(m1, new_vx, self.cmd_vx_tgt))
        self.cmd_vy.copy_(torch.where(m1, torch.zeros_like(new_vy), self.cmd_vy))
        self.cmd_vy_tgt.copy_(torch.where(m1, new_vy, self.cmd_vy_tgt))
        self.turn_rate.copy_(torch.where(m1, new_tr, self.turn_rate))
        self.cmd_wz.copy_(torch.where(m1, new_tr, self.cmd_wz))
        self.target_yaw.copy_(torch.where(m1, yaw, self.target_yaw))
        self.cmd_timer.copy_(torch.where(m1, torch.randint(75, 150, (n,), device=self.device), self.cmd_timer))
        self.strength_scale.copy_(torch.where(m1, new_s, self.strength_scale))
        self.step_buf.copy_(torch.where(m1, torch.zeros_like(self.step_buf), self.step_buf))
        self.push_timer.copy_(torch.where(m1, torch.zeros_like(self.push_timer), self.push_timer))
        self.push_cd.copy_(torch.where(m1, torch.randint(60, 145, (n,), device=self.device), self.push_cd))

    def _inertialize_step(self, clip_id: torch.Tensor, q_raw: torch.Tensor, qd_raw: torch.Tensor, rz_raw: torch.Tensor, pit_raw: torch.Tensor):
        """
        Exact Unreal Engine 5 / Gears of War Event-Triggered 2nd-Order Critically-Damped Inertializer:
          - ZERO false triggers & literally 0.000000 lag during steady Walk/Sprint/Skills!
          - EXACT C1 continuous position + velocity blend (~0.14s) ONLY when `clip_id` switches!
        """
        dt = self.dt; w = self.inert_w; e = self.inert_e
        changed = (clip_id != self.prev_clip_id)
        c1 = changed.float()
        c2 = changed.unsqueeze(-1).float()
        self.prev_clip_id.copy_(clip_id)

        # On exact transition frame, snap offset to (previous smoothed target - new raw target) -> ZERO discontinuity!
        self.inert_dq.copy_(torch.where(changed.unsqueeze(-1), self.q_ref - q_raw, self.inert_dq))
        self.inert_dv.copy_(torch.where(changed.unsqueeze(-1), self.qd_ref - qd_raw, self.inert_dv))
        self.inert_drz.copy_(torch.where(changed, self.rz_ref - rz_raw, self.inert_drz))
        self.inert_vrz.copy_(torch.where(changed, torch.zeros_like(self.inert_vrz), self.inert_vrz))
        self.inert_dpit.copy_(torch.where(changed, self.pitch_ref - pit_raw, self.inert_dpit))
        self.inert_vpit.copy_(torch.where(changed, torch.zeros_like(self.inert_vpit), self.inert_vpit))

        # Analytical critically-damped spring decay (0 overshoot, unconditionally stable!)
        j1 = self.inert_dv + w * self.inert_dq
        self.inert_dq.copy_((self.inert_dq + j1 * dt) * e)
        self.inert_dv.copy_((self.inert_dv - j1 * w * dt) * e)
        q_sm = torch.clamp(q_raw + self.inert_dq, self.jnt_min, self.jnt_max)
        qd_sm = torch.clamp(qd_raw + self.inert_dv, -18.0, 18.0)

        j1r = self.inert_vrz + w * self.inert_drz
        self.inert_drz.copy_((self.inert_drz + j1r * dt) * e)
        self.inert_vrz.copy_((self.inert_vrz - j1r * w * dt) * e)
        rz_sm = rz_raw + self.inert_drz

        j1p = self.inert_vpit + w * self.inert_dpit
        self.inert_dpit.copy_((self.inert_dpit + j1p * dt) * e)
        self.inert_vpit.copy_((self.inert_vpit - j1p * w * dt) * e)
        pit_sm = pit_raw + self.inert_dpit

        return q_sm, qd_sm, rz_sm, pit_sm

    def _pre_physics(self):
        act = torch.clamp(self._act_in, -1.0, 1.0)
        q_cur = self.qpos[:, 7:46]
        ppos = self.qpos[:, 0:3]

        # 1. Advance active one-shot parkour skills & trigger mid-stride transitions!
        self.skill_grace.copy_(torch.clamp(self.skill_grace - 1, min=0))
        in_oneshot = (self.skill_mode >= SK_DUCK) & (self.skill_mode <= SK_SLIDE)
        self.skill_step.add_(in_oneshot.long())
        done_sk = in_oneshot & (self.skill_step >= self.skill_dur)
        self.skill_mode.copy_(torch.where(done_sk, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(done_sk, torch.zeros_like(self.skill_step), self.skill_step))
        self.skill_grace.copy_(torch.where(done_sk, torch.full_like(self.skill_grace, 18), self.skill_grace))
        self.skill_cd.copy_(torch.where(done_sk, torch.randint(32, 72, (self.n_envs,), device=self.device), self.skill_cd))

        if not self.eval_mode:
            # Dedicated Parkour Skill Trigger (each parkour env runs its assigned Duck / Jump / Slide cleanly!)
            self.skill_cd.sub_(1)
            can_trig = self.is_parkour_env & (self.skill_mode == SK_LOCO) & (self.skill_cd <= 0) & (self.cmd_vx > 3.0)
            pick_sk = self.parkour_role
            pick_dur = torch.where(pick_sk == SK_DUCK, torch.full_like(self.skill_dur, SKILL_STEPS[SK_DUCK]),
                       torch.where(pick_sk == SK_JUMP, torch.full_like(self.skill_dur, SKILL_STEPS[SK_JUMP]),
                                                       torch.full_like(self.skill_dur, SKILL_STEPS[SK_SLIDE])))
            self.skill_mode.copy_(torch.where(can_trig, pick_sk, self.skill_mode))
            self.skill_dur.copy_(torch.where(can_trig, pick_dur, self.skill_dur))
            self.skill_step.copy_(torch.where(can_trig, torch.zeros_like(self.skill_step), self.skill_step))

            # Resample locomotion/omni/crouch commands cleanly
            self.cmd_timer.sub_(1)
            resamp = (self.cmd_timer <= 0) & (~self.is_stair_env) & (~self.is_parkour_env)
            u = torch.rand(self.n_envs, device=self.device)
            nxt_v_flat = torch.where(u < 0.14, torch.zeros_like(u),
                         torch.where(u < 0.44, 0.90 + torch.rand(self.n_envs, device=self.device) * 0.85,
                         torch.where(u < 0.74, 1.85 + torch.rand(self.n_envs, device=self.device) * 1.10,
                                               3.00 + torch.rand(self.n_envs, device=self.device) * 1.15)))
            u2 = torch.rand(self.n_envs, device=self.device)
            nxt_vx_o = torch.where(u2 < 0.36, 0.75 + torch.rand(self.n_envs, device=self.device) * 0.80,
                       torch.where(u2 < 0.68, torch.zeros_like(u), -(0.65 + torch.rand(self.n_envs, device=self.device) * 0.50)))
            nxt_vy_o = torch.where((u2 >= 0.36) & (u2 < 0.68), torch.where(torch.rand(self.n_envs, device=self.device) < 0.5, 1.0, -1.0) * (0.70 + torch.rand(self.n_envs, device=self.device) * 0.55), torch.zeros_like(u))
            use_omni = self.is_weapon_env | (torch.rand(self.n_envs, device=self.device) < 0.30)
            is_cr_now = self.skill_mode == SK_CROUCH
            # Allow seamless mid-episode crouch <-> upright transitions on flat non-weapon envs!
            tog_cr = resamp & (~self.is_weapon_env) & (torch.rand(self.n_envs, device=self.device) < 0.22)
            new_m_cr = torch.where(is_cr_now, torch.zeros_like(self.skill_mode), torch.full_like(self.skill_mode, SK_CROUCH))
            self.skill_mode.copy_(torch.where(tog_cr, new_m_cr, self.skill_mode))
            is_cr_now = self.skill_mode == SK_CROUCH

            nxt_v = torch.where(is_cr_now, 1.25 + torch.rand(self.n_envs, device=self.device) * 0.35, torch.where(use_omni, nxt_vx_o, nxt_v_flat))
            nxt_vy = torch.where(is_cr_now, torch.zeros_like(u), torch.where(use_omni, nxt_vy_o, torch.zeros_like(u)))
            want_tr = torch.rand(self.n_envs, device=self.device) < 0.50
            nxt_tr = torch.where(want_tr, (torch.rand(self.n_envs, device=self.device) * 2.0 - 1.0) * 1.10, torch.zeros_like(self.turn_rate))

            self.cmd_vx_tgt.copy_(torch.where(resamp, nxt_v, self.cmd_vx_tgt))
            self.cmd_vy_tgt.copy_(torch.where(resamp, nxt_vy, self.cmd_vy_tgt))
            self.turn_rate.copy_(torch.where(resamp, nxt_tr, self.turn_rate))
            self.cmd_timer.copy_(torch.where(resamp, torch.randint(80, 155, (self.n_envs,), device=self.device), self.cmd_timer))

            self.cmd_vx.add_(torch.clamp(self.cmd_vx_tgt - self.cmd_vx, -0.06, 0.06))
            self.cmd_vy.add_(torch.clamp(self.cmd_vy_tgt - self.cmd_vy, -0.06, 0.06))
            self.target_yaw.copy_(wrap_pi_gpu(self.target_yaw + self.turn_rate * self.dt))

        fwd_w, up_w_pre = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        yaw_pre = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy_p, sy_p = torch.cos(yaw_pre), torch.sin(yaw_pre)
        dyaw_pre = wrap_pi_gpu(self.target_yaw - yaw_pre)
        self.cmd_wz.copy_(torch.clamp(dyaw_pre * 2.0, -1.50, 1.50))

        # 2. Sample raw reference clip (Riglet / Extra Omni+Stairs / Baked V4.1 Layer 1 Skills!)
        z_base, _, _, z_close, z_near, _, _ = self._sense_terrain_gpu(ppos, cy_p, sy_p)
        on_st_up = ((z_close - z_base) > 0.08) | ((z_near - z_base) > 0.08)
        on_st_dn = (~on_st_up) & (((z_close - z_base) < -0.08) | ((z_near - z_base) < -0.08))
        is_str_l = (~on_st_up) & (~on_st_dn) & (self.cmd_vy > 0.30) & (torch.abs(self.cmd_vy) > torch.abs(self.cmd_vx))
        is_str_r = (~on_st_up) & (~on_st_dn) & (self.cmd_vy < -0.30) & (torch.abs(self.cmd_vy) > torch.abs(self.cmd_vx))
        is_back  = (~on_st_up) & (~on_st_dn) & (~is_str_l) & (~is_str_r) & (self.cmd_vx < -0.25)
        is_pivot = (~on_st_up) & (~on_st_dn) & (torch.hypot(self.cmd_vx, self.cmd_vy) < 0.18) & (torch.abs(self.cmd_wz) > 0.30)
        use_extra = on_st_up | on_st_dn | is_str_l | is_str_r | is_back

        ct_p, st_p = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_act_pre = torch.clamp(ct_p * self.qvel[:, 0] + st_p * self.qvel[:, 1], 0.0, 4.5)
        v_fwd_cmd = torch.clamp(self.cmd_vx, min=0.0)
        v_goal = torch.where(is_pivot, torch.full_like(v_fwd_cmd, 0.55),
                 torch.where(v_fwd_cmd < 0.18, torch.zeros_like(v_fwd_cmd),
                             torch.clamp(v_fwd_cmd, torch.clamp(v_act_pre - 0.55, min=0.0), v_act_pre + 1.15)))
        self.v_blend.add_(torch.clamp(v_goal - self.v_blend, -0.06, 0.06))

        ex_idx = torch.where(on_st_up, torch.zeros_like(self.step_buf),
                 torch.where(on_st_dn, torch.ones_like(self.step_buf),
                 torch.where(is_str_l, torch.full_like(self.step_buf, 2),
                 torch.where(is_str_r, torch.full_like(self.step_buf, 3), torch.full_like(self.step_buf, 4)))))
        cad_core = self.blend.sample_cadence(self.v_blend)
        cad_ex = self.blend.ex_cad[ex_idx]
        is_cr = self.skill_mode == SK_CROUCH
        cad = torch.where(is_cr, torch.full_like(cad_core, self.skills.crouch_cad), torch.where(use_extra, cad_ex, cad_core))
        self.phase.copy_(torch.remainder(self.phase + cad * self.dt, 1.0))

        q_c, qd_c, rz_c, pt_c, ee_c, _ = self.blend.sample(self.v_blend, self.phase)
        q_e, qd_e, rz_e, pt_e, ee_e = self.blend.sample_extra(ex_idx, self.phase)
        ue2 = use_extra.unsqueeze(-1)
        q_raw = torch.where(ue2, q_e, q_c)
        qd_raw = torch.where(ue2, qd_e, qd_c)
        rz_raw = torch.where(use_extra, rz_e, rz_c)
        pt_raw = torch.where(use_extra, pt_e, pt_c)
        rl_raw = torch.zeros_like(pt_raw)
        ee_raw = torch.where(ue2, ee_e, ee_c)

        # Override with baked V4.1 Layer 1 skills (`crouch=0, duck=1, jump=2, slide=3`) when skill_mode != SK_LOCO!
        use_sk = self.skill_mode != SK_LOCO
        sk_tbl_idx = torch.where(self.skill_mode == SK_CROUCH, torch.zeros_like(self.skill_mode),
                     torch.clamp(self.skill_mode, 1, 3))
        sk_u = torch.where(is_cr, self.phase, torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float() - 1.0, min=1.0), 0.0, 1.0))
        q_sk, qd_sk, rz_sk, pt_sk, rl_sk, ee_sk = self.skills.sample(sk_tbl_idx, sk_u, is_cr)
        us2 = use_sk.unsqueeze(-1)
        q_raw = torch.where(us2, q_sk, q_raw)
        qd_raw = torch.where(us2, qd_sk, qd_raw)
        rz_raw = torch.where(use_sk, rz_sk, rz_raw)
        pt_raw = torch.where(use_sk, pt_sk, pt_raw)
        rl_raw = torch.where(use_sk, rl_sk, rl_raw)
        ee_raw = torch.where(us2, ee_sk, ee_raw)

        # Weapon-overlay upper body replacement
        q_raw[:, :25] = torch.where(self.is_weapon_env.unsqueeze(-1), self.wp_upper_tgt, q_raw[:, :25])
        qd_raw[:, :25] = torch.where(self.is_weapon_env.unsqueeze(-1), torch.zeros_like(qd_raw[:, :25]), qd_raw[:, :25])

        # VCR World-Horizon Head Stabilization on normal upright unarmed locomotion (NOT during Duck/Slide where head tucks!)
        vcr_on = (~self.is_weapon_env) & (self.skill_mode == SK_LOCO)
        up_fwd_p = cy_p * up_w_pre[:, 0] + sy_p * up_w_pre[:, 1]
        up_lat_p = -sy_p * up_w_pre[:, 0] + cy_p * up_w_pre[:, 1]
        pel_p_pre = torch.atan2(up_fwd_p, torch.clamp(up_w_pre[:, 2], min=0.2))
        pel_r_pre = torch.atan2(up_lat_p, torch.clamp(up_w_pre[:, 2], min=0.2))
        th_p_pre = pel_p_pre + q_cur[:, 0] + q_cur[:, 3]
        th_r_pre = pel_r_pre - q_cur[:, 1] - q_cur[:, 4]
        hd_p_vcr = torch.where(on_st_dn, torch.full_like(th_p_pre, 0.16), torch.zeros_like(th_p_pre))
        q_raw[:, 6] = torch.where(vcr_on, torch.clamp(-0.56 * (th_p_pre - hd_p_vcr) - 0.015, -0.45, 0.42), q_raw[:, 6])
        q_raw[:, 7] = torch.where(vcr_on, torch.clamp(+1.05 * th_r_pre, -0.38, 0.38), q_raw[:, 7])
        q_raw[:, 8] = torch.where(vcr_on, torch.clamp(0.28 * dyaw_pre + 0.10 * self.cmd_wz, -0.35, 0.35), q_raw[:, 8])
        q_raw[:, 9] = torch.where(vcr_on, torch.clamp(-0.44 * (th_p_pre - hd_p_vcr) - 0.010, -0.35, 0.32), q_raw[:, 9])
        q_raw[:, 10] = torch.where(vcr_on, torch.clamp(0.20 * dyaw_pre + 0.08 * self.cmd_wz, -0.25, 0.25), q_raw[:, 10])
        qd_raw[:, 6:11] = torch.where(vcr_on.unsqueeze(-1), torch.zeros_like(qd_raw[:, 6:11]), qd_raw[:, 6:11])

        # 3. EXACT EVENT-TRIGGERED 2nd-ORDER INERTIALIZATION (0 lag in steady gait, silky ~0.14s C1 blend on state switch!)
        cur_clip_id = torch.where(use_sk, self.skill_mode, torch.where(use_extra, 10 + ex_idx, torch.zeros_like(self.skill_mode)))
        q_sm, qd_sm, rz_sm, pt_sm = self._inertialize_step(cur_clip_id, q_raw, qd_raw, rz_raw, pt_raw)
        self.q_ref.copy_(q_sm)
        self.qd_ref.copy_(qd_sm)
        self.rz_ref.copy_(rz_sm)
        self.pitch_ref.copy_(pt_sm)
        self.roll_ref.copy_(rl_raw)
        self.ee_ref.copy_(ee_raw)

        # 4. Residual PD target (STRICTLY 0.0 N / 0.0 Nm pelvis root forces!)
        # Skill-conditioned residual scale: 100% bit-exact during Walk/Sprint, boosted athletic authority during Duck/Jump/Slide!
        self.act_filt.copy_(self.act_filt + self.alpha_vec * (act - self.act_filt))
        q_ff = self.q_ref + self.vel_lead_t * self.qd_ref
        in_sk_or_gr = (self.skill_mode != SK_LOCO) | (self.skill_grace > 0)
        sc_eff = torch.where(in_sk_or_gr.unsqueeze(-1), self.skill_act_scale, self.act_scale)
        q_des = torch.clamp(q_ff + sc_eff * self.act_filt, self.jnt_min, self.jnt_max)
        q_des[:, 6:25] = torch.where(self.is_weapon_env.unsqueeze(-1), self.wp_upper_tgt[:, 6:25], q_des[:, 6:25])
        q_eff = torch.clamp(q_cur + (q_des - q_cur) * self.strength_scale.unsqueeze(-1), self.jnt_min, self.jnt_max)
        self.q_tgt_new.copy_(q_eff)

        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])

        # ZERO pelvis forces! Only external shoves (disabled during active Jump/Slide) & weapon load/recoil
        self.xfrc.zero_()
        if not self.eval_mode:
            self.push_cd.sub_(1)
            trig = (self.push_cd <= 0) & (self.skill_mode == SK_LOCO) & (torch.rand(self.n_envs, device=self.device) < 0.05) & ((ppos[:, 2] - z_base) > 0.72)
            ang = torch.rand(self.n_envs, device=self.device) * 6.283
            mag = 95.0 + torch.rand(self.n_envs, device=self.device) * 120.0
            new_pv = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), torch.full_like(mag, 18.0)], dim=-1)
            self.push_vec.copy_(torch.where(trig.unsqueeze(-1), new_pv, self.push_vec))
            self.push_timer.copy_(torch.where(trig, torch.full_like(self.push_timer, 3), self.push_timer))
            self.push_cd.copy_(torch.where(self.push_cd <= 0, torch.randint(75, 155, (self.n_envs,), device=self.device), self.push_cd))
            active_p = self.push_timer > 0
            self.xfrc[:, self.thorax_id, 0:3].copy_(torch.where(active_p.unsqueeze(-1), self.push_vec, self.xfrc[:, self.thorax_id, 0:3]))
            self.push_timer.copy_(torch.clamp(self.push_timer - 1, min=0))

            wp_m = self.is_weapon_env.float()
            self.xfrc[:, self.r_hand_id, 2].add_(-31.5 * wp_m)
            trig_rec = self.is_weapon_env & (self.wp_recoil_timer <= 0) & (torch.rand(self.n_envs, device=self.device) < 0.035)
            self.wp_recoil_timer.copy_(torch.where(trig_rec, torch.full_like(self.wp_recoil_timer, 2), self.wp_recoil_timer))
            rec_on = (self.wp_recoil_timer > 0).float() * wp_m
            self.xfrc[:, self.thorax_id, 0].add_(-115.0 * rec_on * cy_p)
            self.xfrc[:, self.thorax_id, 1].add_(-115.0 * rec_on * sy_p)
            self.wp_recoil_timer.copy_(torch.clamp(self.wp_recoil_timer - 1, min=0))

    def _post_physics(self):
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)
        obs = self._compute_state()

        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, _, _, _, _ = self._sense_terrain_gpu(ppos, cy, sy)
        rz_rel = ppos[:, 2] - z_base

        ct, st = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_fwd_t = ct * self.qvel[:, 0] + st * self.qvel[:, 1]
        v_lat_t = -st * self.qvel[:, 0] + ct * self.qvel[:, 1]
        wz = self.qvel[:, 5]
        dyaw = wrap_pi_gpu(self.target_yaw - yaw)

        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]
        dq_low = q_j[:, 25:39] - self.q_ref[:, 25:39]
        dq_up = q_j[:, 0:25] - self.q_ref[:, 0:25]
        dqd_k = (qd_j[:, self.amp_dof_idx_t] - self.qd_ref[:, self.amp_dof_idx_t]) * 0.1
        kb_w = self.xpos[:, self.key_bid_t, :]
        dx = kb_w[:, :, 0] - ppos[:, 0:1]; dy = kb_w[:, :, 1] - ppos[:, 1:2]
        ee_cur = torch.stack([cy.unsqueeze(1)*dx + sy.unsqueeze(1)*dy, -sy.unsqueeze(1)*dx + cy.unsqueeze(1)*dy, kb_w[:, :, 2] - z_base.unsqueeze(1)], dim=-1).reshape(self.n_envs, 15)
        dee_k = ee_cur - self.ee_ref
        dee_feet = dee_k[:, 9:15]

        is_loco  = self.skill_mode == SK_LOCO
        is_duck  = self.skill_mode == SK_DUCK
        is_jump  = self.skill_mode == SK_JUMP
        is_slide = self.skill_mode == SK_SLIDE
        is_crouch = self.skill_mode == SK_CROUCH
        sk_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        in_grace = self.skill_grace > 0

        # Head & foot real physical clearances
        hd_p = self.xpos[:, self.head_id, :]
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]
        head_z_rel = hd_p[:, 2] - z_base
        head_x_rel = cy * (hd_p[:, 0] - ppos[:, 0]) + sy * (hd_p[:, 1] - ppos[:, 1])
        min_ft_z = torch.minimum(lf_p[:, 2] - z_l, rf_p[:, 2] - z_r) - 0.072

        # Telemetry accumulation (GPU, zero CPU sync!)
        dk_mid = is_duck & (sk_u >= 0.25) & (sk_u <= 0.72)
        self.m_duck_hdz.add_(torch.where(dk_mid, head_z_rel, torch.zeros_like(head_z_rel)))
        self.m_duck_hdx.add_(torch.where(dk_mid, head_x_rel, torch.zeros_like(head_x_rel)))
        self.m_duck_cnt.add_(dk_mid.float())
        jp_mid = is_jump & (sk_u >= 0.34) & (sk_u <= 0.64)
        self.m_jump_ftz.add_(torch.where(jp_mid, min_ft_z, torch.zeros_like(min_ft_z)))
        self.m_jump_cnt.add_(jp_mid.float())
        sl_mid = is_slide & (sk_u >= 0.22) & (sk_u <= 0.68)
        self.m_slide_hdz.add_(torch.where(sl_mid, head_z_rel, torch.zeros_like(head_z_rel)))
        self.m_slide_cnt.add_(sl_mid.float())

        # 1. DeepMimic Imitation across ALL Layer 1 skills!
        w_up_imit = torch.where(self.is_weapon_env, torch.full_like(up_z, 0.20), torch.ones_like(up_z))
        r_q = 2.40 * torch.exp(-1.15 * torch.sum(dq_low ** 2, dim=-1)) + 2.00 * w_up_imit * torch.exp(-2.20 * torch.sum(dq_up ** 2, dim=-1))
        r_qd = 0.75 * torch.exp(-1.5 * torch.mean(dqd_k ** 2, dim=-1))
        r_ee = torch.where(
            self.is_weapon_env,
            2.60 * torch.exp(-32.0 * torch.mean(dee_feet ** 2, dim=-1)),
            2.80 * torch.exp(-30.0 * torch.mean(dee_k ** 2, dim=-1)),
        )
        r_rz = 1.65 * torch.exp(-42.0 * (rz_rel - self.rz_ref) ** 2)

        # 2. Pelvis pitch/roll/yaw attitude tracking (adapts automatically to Duck +0.46 & Slide -1.22!)
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        up_lat = -sy * up_w[:, 0] + cy * up_w[:, 1]
        wx_loc = cy * self.qvel[:, 3] + sy * self.qvel[:, 4]
        wy_loc = -sy * self.qvel[:, 3] + cy * self.qvel[:, 4]
        bank_tgt = torch.where(is_slide, torch.sin(self.roll_ref), torch.clamp(v_fwd_t * wz / 9.81, -0.26, 0.26))
        pitch_tgt = torch.sin(self.pitch_ref)
        r_rot = 2.80 * torch.exp(-34.0 * (up_lat - bank_tgt) ** 2 - 28.0 * (up_fwd - pitch_tgt) ** 2)
        r_angvel = (
            1.60 * (~is_slide).float() * torch.exp(-2.4 * (wx_loc ** 2 + wy_loc ** 2))
            + 1.60 * torch.exp(-3.6 * ((wz - self.cmd_wz) ** 2))
        )

        # 3. Velocity Tracking (realistic physical deceleration curve during Power-Slide!)
        v_cmd_eff = torch.where(
            is_slide,
            torch.where(sk_u < 0.72, self.cmd_vx * (1.0 - 0.55 * sk_u), self.cmd_vx * 0.72),
            self.cmd_vx,
        )
        v_cmd_mag = torch.hypot(v_cmd_eff, self.cmd_vy)
        is_omni_flat = (~self.is_stair_env) & is_loco & ((self.cmd_vx < -0.20) | (torch.abs(self.cmd_vy) > 0.25))
        v_err2 = (v_fwd_t - v_cmd_eff) ** 2 + 3.20 * (v_lat_t - self.cmd_vy) ** 2
        r_vel = (1.0 + 0.65 * is_omni_flat.float()) * (3.20 * torch.exp(-0.95 * v_err2) + 2.40 * torch.exp(-3.80 * v_err2))
        v_dot = v_fwd_t * v_cmd_eff + v_lat_t * self.cmd_vy
        v_ratio = torch.clamp(v_dot / torch.clamp(v_cmd_mag * v_cmd_mag, min=0.25), -0.35, 1.05)
        r_prog = 1.65 * v_ratio * (v_cmd_mag > 0.25).float() * ((up_z > 0.75) | is_slide).float()
        vel_gate = torch.where(is_slide | is_jump, torch.ones_like(v_fwd_t),
                   torch.where(v_cmd_mag > 0.30, 0.25 + 0.75 * torch.exp(-0.65 * v_err2), torch.ones_like(v_fwd_t)))
        r_head = 1.90 * torch.exp(-7.5 * (dyaw ** 2))

        # 4. Dedicated Zero-Loophole Parkour Skill Rewards (Duck, Vault Leap, Power-Slide!)
        # A) LOW-DUCK: STRICT forward athletic sprint duck (head_x > +0.16m, head_z ~ 1.02m -> skull_top ~ 1.22m < 1.34m beam!)
        r_duck = is_duck.float() * (
            4.50 * dk_mid.float() * torch.exp(-26.0 * (head_z_rel - 1.02) ** 2 - 22.0 * (head_x_rel - 0.24) ** 2)
            - 16.0 * dk_mid.float() * torch.clamp(head_z_rel - 1.12, min=0.0)   # MUST clear 1.34m beam!
            - 18.0 * dk_mid.float() * torch.clamp(0.12 - head_x_rel, min=0.0)   # IMPOSSIBLE to backward-limbo!
            - 14.0 * is_duck.float() * torch.clamp(-q_j[:, 0], min=0.0)         # lumbar NEVER arches backward!
        )
        # B) VAULT LEAP: explosive takeoff vz -> clear > 0.58m box with BOTH feet -> controlled upright landing!
        jp_launch = is_jump & (sk_u >= 0.14) & (sk_u <= 0.34)
        jp_land   = is_jump & (sk_u >= 0.76)
        r_jump = is_jump.float() * (
            5.50 * jp_launch.float() * torch.clamp(self.qvel[:, 2] / 2.6, 0.0, 1.5) * (up_z > 0.80).float()
            + 6.50 * jp_mid.float() * torch.clamp(min_ft_z / 0.62, 0.0, 1.25) * (up_z > 0.75).float()
            + 3.50 * jp_land.float() * torch.exp(-16.0 * (up_z - 1.0) ** 2)
        )
        # C) POWER-SLIDE: low skim under 1.10m barrier (head_z < 0.88m -> skull_top < 1.08m!) + clean pop-up to upright!
        sl_pop = is_slide & (sk_u >= 0.76)
        r_slide = is_slide.float() * (
            4.80 * sl_mid.float() * torch.exp(-18.0 * (head_z_rel - 0.80) ** 2)
            - 12.0 * sl_mid.float() * torch.clamp(head_z_rel - 0.90, min=0.0)
            + 5.20 * sl_pop.float() * torch.exp(-10.0 * (rz_rel - 0.86) ** 2 - 14.0 * (up_z - 0.96) ** 2)
            + 2.40 * sl_mid.float() * torch.clamp(v_fwd_t / 2.8, 0.0, 1.1)
        )

        # 5. Upright sober poise ONLY on normal upright locomotion (`is_loco & ~in_grace`)
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.2))
        pel_roll = torch.atan2(up_lat, torch.clamp(up_z, min=0.2))
        th_pitch = pel_pitch + q_j[:, 0] + q_j[:, 3]
        th_roll = pel_roll - q_j[:, 1] - q_j[:, 4]
        hd_pitch = th_pitch + q_j[:, 6] + q_j[:, 9]
        hd_roll = th_roll - q_j[:, 7]
        loco_clean = (is_loco & (~in_grace)).float()
        th_p_tgt = torch.where(self.is_weapon_env, torch.full_like(up_z, 0.12),
                   torch.where(self.cmd_vx > 2.60, torch.full_like(up_z, 0.14), torch.full_like(up_z, 0.08)))
        r_sober = loco_clean * (
            3.20 * torch.exp(-44.0 * (th_pitch - th_p_tgt) ** 2 - 75.0 * (th_roll - bank_tgt) ** 2)
            + 1.35 * w_up_imit * torch.exp(-45.0 * (hd_pitch ** 2) - 55.0 * (hd_roll ** 2))
            - 3.8 * torch.clamp(torch.clamp(-th_pitch, min=0.0) ** 2, max=0.25)
            - 2.2 * torch.clamp(torch.clamp(th_pitch - 0.28, min=0.0) ** 2, max=0.25)
        )

        # 6. Grounded foot slip & anti-jitter smoothness
        lf_vxy2 = torch.sum(((lf_p[:, 0:2] - self.prev_lf_xy) / self.dt) ** 2, dim=-1)
        rf_vxy2 = torch.sum(((rf_p[:, 0:2] - self.prev_rf_xy) / self.dt) ** 2, dim=-1)
        lf_on = ((lf_p[:, 2] - z_l) < 0.088).float()
        rf_on = ((rf_p[:, 2] - z_r) < 0.088).float()
        valid_sm = (self.step_buf > 2).float()
        r_slip = -0.48 * valid_sm * (~is_slide).float() * (lf_on * torch.clamp(lf_vxy2, max=4.0) + rf_on * torch.clamp(rf_vxy2, max=4.0))

        act_cur = torch.clamp(self._act_in, -1.0, 1.0)
        d1_act = torch.mean((act_cur - self.prev_act) ** 2, dim=-1)
        d2_act = torch.mean((act_cur - 2.0 * self.prev_act + self.prev2_act) ** 2, dim=-1)
        dtau = torch.mean(((self.act_force - self.prev_force) / self.gear_t) ** 2, dim=-1)
        tau_norm = torch.mean((self.act_force / self.gear_t) ** 2, dim=-1)
        qdd_norm = torch.mean(((qd_j - self.prev_qd) / 15.0) ** 2, dim=-1)
        self.prev2_act.copy_(self.prev_act); self.prev_act.copy_(act_cur)
        self.prev_force.copy_(self.act_force); self.prev_qd.copy_(qd_j)
        r_smooth = valid_sm * (-1.8 * d1_act - 3.2 * d2_act - 6.5 * dtau - 0.8 * qdd_norm - 0.25 * tau_norm)

        r_stair_prog = 2.20 * self.is_stair_env.float() * torch.clamp(ppos[:, 0] / 8.5, 0.0, 1.0) * (up_z > 0.78).float()
        r_stair_ctr = 1.50 * self.is_stair_env.float() * torch.exp(-18.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2) * (up_z > 0.78).float()

        r_form = vel_gate * (r_q + r_qd + r_ee + r_rz + r_rot + r_angvel + r_sober + 0.50)
        reward = 0.28 * (r_form + r_vel + r_prog + r_head + r_duck + r_jump + r_slide + r_slip + r_smooth + r_stair_prog + r_stair_ctr)

        # Smart Skill-Aware Fall Termination (DOES NOT wrongly kill low baseball Power-Slide!)
        bad_num = torch.isnan(self.qpos).any(dim=-1) | torch.isnan(self.qvel).any(dim=-1) | (rz_rel > 2.6)
        sl_active = is_slide & (sk_u < 0.86)
        fallen_std = (rz_rel < 0.42) | (up_z < 0.35)
        fallen_sl  = (rz_rel < 0.12) | (up_z < -0.15)
        fallen = torch.where(sl_active, fallen_sl, fallen_std) | bad_num

        stair_done = self.is_stair_env & (ppos[:, 0] > 9.2)
        timeout = (self.step_buf >= self.max_steps) | stair_done
        dones = fallen | timeout
        reward = torch.where(fallen, torch.full_like(reward, -1.8), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=8.0, neginf=-2.5)

        self._rew_buf.copy_(reward)
        self._done_buf.copy_(dones)
        self._reset_masked(dones)
        obs_reset = self._compute_state(use_ref_ee=True)
        self.obs_buf.copy_(torch.where(dones.unsqueeze(-1), obs_reset, obs))

    def step(self, actions: torch.Tensor):
        self._act_in.copy_(actions)
        self._pre_graph.replay()
        wp.capture_launch(self.step_graph)
        self._post_graph.replay()
        return self.obs_buf, self._rew_buf, self._done_buf

    def pop_telemetry(self) -> dict:
        def _avg(s, c):
            cn = float(c.sum().item())
            return float(s.sum().item()) / cn if cn > 0.5 else 0.0
        out = {
            "duck_hdZ": _avg(self.m_duck_hdz, self.m_duck_cnt),
            "duck_hdX": _avg(self.m_duck_hdx, self.m_duck_cnt),
            "jump_ftZ": _avg(self.m_jump_ftz, self.m_jump_cnt),
            "slide_hdZ": _avg(self.m_slide_hdz, self.m_slide_cnt),
        }
        self.m_duck_hdz.zero_(); self.m_duck_hdx.zero_(); self.m_duck_cnt.zero_()
        self.m_jump_ftz.zero_(); self.m_jump_cnt.zero_()
        self.m_slide_hdz.zero_(); self.m_slide_cnt.zero_()
        return out
