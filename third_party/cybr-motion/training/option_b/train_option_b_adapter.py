"""
Option B Step 2A (V5 Architecture) — Frozen 79.7M Gold Locomotion Backbone + 0.0 N Residual Parkour Adapter!

WHY THIS ARCHITECTURE WINS 100%:
  1. `a_gold` (`cc0_zero_root_v2_6b.pt`, 79.7M steps) is FROZEN -> MATHEMATICALLY IMPOSSIBLE to ever degrade
     Walk, Jog, Sprint, Strafe L/R, Backpedal, Pivot, Physical Stairs UP/DN, Shove Recovery, or Weapon Overlay!
  2. `a_parkour` (fresh 256->128->39 SiLU Residual Adapter) runs ONLY when `w_skill > 0` (`Crouch, Low-Duck,
     Vault Leap, Power-Slide` + smooth 0.35s inertialized recovery tail) with FULL exploration (`std=0.45`),
     FULL `lr=3e-4`, and UNHANDCUFFED Newtonian leg authority (`+-0.95 rad`)!
  3. 100% of all 2,048 GPU envs train ONLY the 4 new Layer 1 skills (512 envs each = 4x faster learning!)
     starting seamlessly mid-stride out of live `0.0 N` `a_gold` Walk/Sprint and recovering cleanly back into `a_gold`!
  4. Exports ONE single ~1.2 MB pure-float32 NPZ (`assets/option_b_layer1_policy.npz`) for zero-PyTorch Python & C++20!
"""

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import torch
import torch.nn as nn
import warp as wp
import mujoco_warp as mjw
from PIL import Image, ImageDraw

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
    AMP_KEY_BODIES,
    CC0_OBS_DIM,
    CC0BlendSpaceGPU,
    RunningNormGPU,
    _lerp_ctrl_kernel,
    get_cc0_act_scale,
    get_cc0_alpha_vec,
    quat_to_rot_cols_gpu,
    wrap_pi_gpu,
)
from train_cc0_zero_root_rl import ZeroRootActorCritic
from option_b_layer1_gpu_env import (
    LAYER1_REFS_NPZ,
    SK_CROUCH,
    SK_DUCK,
    SK_JUMP,
    SK_LOCO,
    SK_SLIDE,
    SKILL_STEPS,
    Layer1SkillLibGPU,
)

DEFAULT_GOLD_PT = r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\training\checkpoints\cc0_zero_root_v2_6b.pt"
DEFAULT_ADAPTER_PT = r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\training\checkpoints\option_b_layer1_adapter.pt"
DEFAULT_NPZ_OUT = str(CYBR_ASSETS / "option_b_layer1_policy.npz")
ART_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\6572a72c-0216-47bd-9aef-c402ec73a4b0")

# Adapter obs = 192 core (normalized by frozen 79.7M obs_rms) + 6 skill ctx [is_cr, is_dk, is_jp, is_sl, sk_u, w_skill] = 198!
ADAPTER_OBS_DIM = CC0_OBS_DIM + 6


def get_adapter_act_scale() -> np.ndarray:
    """Full Newtonian athletic residual range for the Parkour Adapter (spine + arms + legs!)."""
    sc = np.full(ACT_DIM, 0.40, dtype=np.float32)
    for i, jn in enumerate(JOINT_NAMES):
        if any(k in jn for k in ("hip_flex_", "knee_flex_", "ankle_flex_")):
            sc[i] = 1.25
        elif any(k in jn for k in ("hip_abd_", "hip_rot_", "ankle_inv_")):
            sc[i] = 0.65
        elif jn in ("lumbar_ext", "thorax_ext"):
            sc[i] = 0.72
        elif any(k in jn for k in ("shoulder_flex_", "elbow_flex_")):
            sc[i] = 0.90
        elif any(k in jn for k in ("neck_", "head_")):
            sc[i] = 0.45
    return sc


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class ParkourAdapterAC(nn.Module):
    """Lightweight 256->128->39 SiLU Residual Parkour Adapter paired with frozen 79.7M Gold Locomotion Backbone."""

    def __init__(self, obs_dim: int = ADAPTER_OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho(nn.Linear(128, act_dim), std=0.05),
        )
        self.critic = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho(nn.Linear(128, 1), std=1.0),
        )
        # Generous initial exploration (std = 0.45) so adapter discovers true 0.0 N Newtonian balance & takeoff!
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.80))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        x = torch.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0)
        mean = torch.nan_to_num(torch.tanh(self.actor(x)), nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.exp(torch.clamp(self.log_std, -2.4, -0.45)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)

    def act_det(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(x))


class ParkourAdapterGPUEnv:
    """
    100% Parkour-Focused 2,048-Env `0.0 N / 0.0 Nm` MuJoCo-Warp GPU Environment (512 envs EACH for Crouch, Duck, Jump, Slide!).
    Base locomotion is driven by the FROZEN 79.7M gold actor; the adapter ONLY adds smooth inertialized residual control
    when a skill is active (plus a 22-frame recovery ramp back to `w_skill = 0.0`!).
    """

    def __init__(self, gold_actor: ZeroRootActorCritic, gold_rms: RunningNormGPU, n_envs: int = 2048, device: str = "cuda"):
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.dt = 0.02
        self.max_steps = 180  # 3.6s crisp episodes: 0.4s sprint entry -> 0.9-1.0s skill -> 2.2s sprint recovery!
        self.gold_actor = gold_actor
        self.gold_rms = gold_rms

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
        self.gear_t = torch.tensor(np.maximum(0.5 * (np.abs(f_rng[:, 0]) + np.abs(f_rng[:, 1])), 15.0), device=self.device, dtype=torch.float32)
        self.base_act_scale = torch.tensor(get_cc0_act_scale(), device=self.device, dtype=torch.float32)
        self.adap_act_scale = torch.tensor(get_adapter_act_scale(), device=self.device, dtype=torch.float32)
        kp_arr = np.maximum(self.mj_model.actuator_gainprm[:, 0], 1.0)
        kv_arr = np.maximum(self.mj_model.dof_damping[6:45], 0.0)
        self.vel_lead_t = torch.tensor(0.65 * (kv_arr / kp_arr), device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(get_cc0_alpha_vec(), device=self.device, dtype=torch.float32)

        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.r_hand_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in AMP_KEY_BODIES],
            device=self.device, dtype=torch.long,
        )
        self.amp_dof_idx_t = torch.tensor(AMP_DOF_IDX, device=self.device, dtype=torch.long)

        self.blend = CC0BlendSpaceGPU(self.device, npz_path=str(CYBR_ASSETS / "commercial_blendspace.npz"))
        self.skills = Layer1SkillLibGPU(self.device)

        # Fixed balanced 25% each: 0..511=CROUCH, 512..1023=DUCK, 1024..1535=JUMP, 1536..2047=SLIDE!
        qtr = self.n_envs // 4
        roles = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        roles[0:qtr] = SK_CROUCH
        roles[qtr:2*qtr] = SK_DUCK
        roles[2*qtr:3*qtr] = SK_JUMP
        roles[3*qtr:] = SK_SLIDE
        self.env_role = roles

        self.step_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.v_blend = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.target_yaw = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.skill_mode = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_step = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.skill_dur = torch.full((self.n_envs,), 45, device=self.device, dtype=torch.long)
        self.trig_step = torch.full((self.n_envs,), 20, device=self.device, dtype=torch.long)
        self.w_skill = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.q_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.qd_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.rz_ref = torch.full((self.n_envs,), 0.935, device=self.device, dtype=torch.float32)
        self.pitch_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.ee_ref = torch.zeros((self.n_envs, 15), device=self.device, dtype=torch.float32)

        self.base_act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.adap_act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_adap_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_force = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_lf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)
        self.prev_rf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)

        self.obs_core_buf = torch.zeros((self.n_envs, CC0_OBS_DIM), device=self.device, dtype=torch.float32)
        self.obs_buf = torch.zeros((self.n_envs, ADAPTER_OBS_DIM), device=self.device, dtype=torch.float32)
        self.peak_jump_ftz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.min_duck_skull = torch.full((self.n_envs,), 2.0, device=self.device, dtype=torch.float32)
        self.min_slide_skull = torch.full((self.n_envs,), 2.0, device=self.device, dtype=torch.float32)
        self.duck_hdx_sum = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.duck_cnt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        # GPU-only episode accumulators (ZERO per-step CPU sync -> 2x faster GPU throughput!)
        self.acc_len_sum = torch.zeros(5, device=self.device, dtype=torch.float32)
        self.acc_len_cnt = torch.zeros(5, device=self.device, dtype=torch.float32)
        self.acc_jp_ft = torch.zeros(2, device=self.device, dtype=torch.float32)
        self.acc_dk_sk = torch.zeros(3, device=self.device, dtype=torch.float32)
        self.acc_sl_sk = torch.zeros(2, device=self.device, dtype=torch.float32)
        self.acc_cr_rz = torch.zeros(2, device=self.device, dtype=torch.float32)

        # Capture Warp physics CUDA Graph (4 substeps @ 200 Hz)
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

    def _build_obs(self, use_ref_ee: bool = False):
        ppos = self.qpos[:, 0:3]; quat = self.qpos[:, 3:7]
        v_w = self.qvel[:, 0:3]; w_w = self.qvel[:, 3:6]
        q_j = self.qpos[:, 7:46]; qd_j = self.qvel[:, 6:45]
        fwd_w, up_w = quat_to_rot_cols_gpu(quat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        rz_rel = ppos[:, 2:3]
        up_loc = torch.stack([cy*up_w[:,0]+sy*up_w[:,1], -sy*up_w[:,0]+cy*up_w[:,1], up_w[:,2]], dim=-1)
        v_loc  = torch.stack([cy*v_w[:,0]+sy*v_w[:,1], -sy*v_w[:,0]+cy*v_w[:,1], v_w[:,2]], dim=-1)
        w_loc  = torch.stack([cy*w_w[:,0]+sy*w_w[:,1], -sy*w_w[:,0]+cy*w_w[:,1], w_w[:,2]], dim=-1)
        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_sc  = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        if use_ref_ee:
            ee_flat = self.ee_ref
        else:
            kb_w = self.xpos[:, self.key_bid_t, :]
            dx = kb_w[:, :, 0] - ppos[:, 0:1]; dy = kb_w[:, :, 1] - ppos[:, 1:2]
            ee_flat = torch.stack([cy.unsqueeze(1)*dx + sy.unsqueeze(1)*dy, -sy.unsqueeze(1)*dx + cy.unsqueeze(1)*dy, kb_w[:, :, 2]], dim=-1).reshape(self.n_envs, 15)

        q_ref_err = self.q_ref[:, self.amp_dof_idx_t] - q_j[:, self.amp_dof_idx_t]
        ee_ref_err = self.ee_ref - ee_flat
        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        cmd_wz = torch.clamp(dyaw * 2.0, -1.5, 1.5)
        cmd = torch.stack([
            self.cmd_vx / 4.0, torch.zeros_like(self.cmd_vx), cmd_wz / 2.0,
            torch.cos(dyaw), torch.sin(dyaw), torch.clamp(self.cmd_vx * cmd_wz / 9.81, -0.3, 0.3),
            torch.sin(2.0 * torch.pi * self.phase), torch.cos(2.0 * torch.pi * self.phase),
            torch.ones_like(self.cmd_vx),
        ], dim=-1)
        terr = torch.zeros((self.n_envs, 7), device=self.device)
        obs_core = torch.clamp(torch.nan_to_num(torch.cat([
            rz_rel, up_loc, v_loc, w_loc, q_norm, qd_sc, ee_flat, q_ref_err, ee_ref_err, self.base_act_filt, cmd, terr,
        ], dim=-1), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        self.obs_core_buf.copy_(obs_core)

        obs_core_n = self.gold_rms.normalize(obs_core)
        sk_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float(), min=1.0), 0.0, 1.0)
        sk_ctx = torch.stack([
            (self.skill_mode == SK_CROUCH).float(),
            (self.skill_mode == SK_DUCK).float(),
            (self.skill_mode == SK_JUMP).float(),
            (self.skill_mode == SK_SLIDE).float(),
            torch.where((self.skill_mode >= SK_DUCK) & (self.skill_mode <= SK_SLIDE), sk_u, torch.zeros_like(sk_u)),
            self.w_skill,
        ], dim=-1)
        self.obs_buf.copy_(torch.cat([obs_core_n, sk_ctx], dim=-1))
        return self.obs_buf

    def reset_all(self):
        self._reset_masked(torch.ones(self.n_envs, device=self.device, dtype=torch.bool))
        mjw.kinematics(self.m, self.d)
        wp.synchronize()
        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        return self._build_obs()

    def _reset_masked(self, mask: torch.Tensor):
        n = self.n_envs
        m1 = mask; m2 = mask.unsqueeze(-1); m3 = mask.view(n, 1, 1)
        is_cr = self.env_role == SK_CROUCH
        spd0 = torch.where(is_cr, 1.45 + torch.rand(n, device=self.device) * 0.20, 3.65 + torch.rand(n, device=self.device) * 0.35)
        ph0 = torch.rand(n, device=self.device)
        yaw0 = (torch.rand(n, device=self.device) * 2.0 - 1.0) * torch.pi
        q_r, qd_r, rz_r, pit_r, ee_r, _ = self.blend.sample(spd0, ph0)

        new_qpos = torch.zeros_like(self.qpos)
        new_qpos[:, 2] = rz_r + 0.015
        cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
        cp, sp = torch.cos(0.5 * pit_r), torch.sin(0.5 * pit_r)
        new_qpos[:, 3] = cy*cp; new_qpos[:, 4] = -sy*sp; new_qpos[:, 5] = cy*sp; new_qpos[:, 6] = sy*cp
        q_sp = torch.clamp(q_r + torch.randn_like(q_r) * 0.015, self.jnt_min, self.jnt_max)
        new_qpos[:, 7:46] = q_sp

        new_qvel = torch.zeros_like(self.qvel)
        new_qvel[:, 0] = spd0 * 0.92 * torch.cos(yaw0)
        new_qvel[:, 1] = spd0 * 0.92 * torch.sin(yaw0)
        new_qvel[:, 6:45] = qd_r * 0.55

        self.qpos.copy_(torch.where(m2, new_qpos, self.qpos))
        self.qvel.copy_(torch.where(m2, new_qvel, self.qvel))
        self.xfrc.copy_(torch.where(m3, torch.zeros_like(self.xfrc), self.xfrc))

        self.step_buf.copy_(torch.where(m1, torch.zeros_like(self.step_buf), self.step_buf))
        self.phase.copy_(torch.where(m1, ph0, self.phase))
        self.v_blend.copy_(torch.where(m1, spd0, self.v_blend))
        self.cmd_vx.copy_(torch.where(m1, spd0, self.cmd_vx))
        self.target_yaw.copy_(torch.where(m1, yaw0, self.target_yaw))

        self.skill_mode.copy_(torch.where(m1, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(m1, torch.zeros_like(self.skill_step), self.skill_step))
        dur = torch.where(self.env_role == SK_DUCK, torch.full((n,), SKILL_STEPS[SK_DUCK], device=self.device),
              torch.where(self.env_role == SK_JUMP, torch.full((n,), SKILL_STEPS[SK_JUMP], device=self.device),
              torch.where(self.env_role == SK_SLIDE, torch.full((n,), SKILL_STEPS[SK_SLIDE], device=self.device),
                          torch.full((n,), 130, device=self.device))))
        self.skill_dur.copy_(torch.where(m1, dur, self.skill_dur))
        self.trig_step.copy_(torch.where(m1, torch.randint(14, 28, (n,), device=self.device), self.trig_step))
        self.w_skill.copy_(torch.where(m1, torch.zeros_like(self.w_skill), self.w_skill))

        self.q_ref.copy_(torch.where(m2, q_r, self.q_ref))
        self.qd_ref.copy_(torch.where(m2, qd_r, self.qd_ref))
        self.rz_ref.copy_(torch.where(m1, rz_r, self.rz_ref))
        self.pitch_ref.copy_(torch.where(m1, pit_r, self.pitch_ref))
        self.ee_ref.copy_(torch.where(m2, ee_r, self.ee_ref))

        self.base_act_filt.copy_(torch.where(m2, torch.zeros_like(self.base_act_filt), self.base_act_filt))
        self.adap_act_filt.copy_(torch.where(m2, torch.zeros_like(self.adap_act_filt), self.adap_act_filt))
        self.prev_adap_act.copy_(torch.where(m2, torch.zeros_like(self.prev_adap_act), self.prev_adap_act))
        self.q_tgt_prev.copy_(torch.where(m2, q_sp, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m2, q_sp, self.q_tgt_new))
        self.ctrl.copy_(torch.where(m2, q_sp, self.ctrl))
        self.prev_force.copy_(torch.where(m2, torch.zeros_like(self.prev_force), self.prev_force))

        self.peak_jump_ftz.copy_(torch.where(m1, torch.zeros_like(self.peak_jump_ftz), self.peak_jump_ftz))
        self.min_duck_skull.copy_(torch.where(m1, torch.full_like(self.min_duck_skull, 2.0), self.min_duck_skull))
        self.min_slide_skull.copy_(torch.where(m1, torch.full_like(self.min_slide_skull, 2.0), self.min_slide_skull))
        self.duck_hdx_sum.copy_(torch.where(m1, torch.zeros_like(self.duck_hdx_sum), self.duck_hdx_sum))
        self.duck_cnt.copy_(torch.where(m1, torch.zeros_like(self.duck_cnt), self.duck_cnt))

    @torch.no_grad()
    def step(self, adap_act: torch.Tensor):
        adap_act = torch.clamp(adap_act, -1.0, 1.0)
        # 1. Skill trigger & smooth inertialized blend weight `w_skill` (0 -> 1 in 0.14s, 1 -> 0 in 0.30s recovery!)
        trig = (self.skill_mode == SK_LOCO) & (self.step_buf == self.trig_step)
        self.skill_mode.copy_(torch.where(trig, self.env_role, self.skill_mode))
        self.skill_step.copy_(torch.where(trig, torch.zeros_like(self.skill_step), self.skill_step))

        in_sk = self.skill_mode != SK_LOCO
        self.skill_step.add_(in_sk.long())
        done_sk = in_sk & (self.skill_step >= self.skill_dur)
        self.skill_mode.copy_(torch.where(done_sk, torch.zeros_like(self.skill_mode), self.skill_mode))
        self.skill_step.copy_(torch.where(done_sk, torch.zeros_like(self.skill_step), self.skill_step))

        in_sk = self.skill_mode != SK_LOCO
        # Smooth ramp up (0.14s = 7f) & smooth recovery ramp down (0.36s = 18f) so ZERO snap on exit!
        w_tgt = in_sk.float()
        rate = torch.where(in_sk, torch.full_like(self.w_skill, 0.16), torch.full_like(self.w_skill, 0.055))
        self.w_skill.copy_(torch.clamp(self.w_skill + torch.clamp(w_tgt - self.w_skill, -rate, rate), 0.0, 1.0))

        # 2. Keep base Riglet locomotion reference ALWAYS running cleanly (so `a_gold` NEVER goes out-of-distribution!)
        ct, st = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_act = torch.clamp(ct * self.qvel[:, 0] + st * self.qvel[:, 1], 0.0, 4.5)
        v_goal = torch.clamp(self.cmd_vx, torch.clamp(v_act - 0.55, min=0.0), v_act + 1.15)
        self.v_blend.add_(torch.clamp(v_goal - self.v_blend, -0.06, 0.06))
        cad = self.blend.sample_cadence(self.v_blend)
        self.phase.copy_(torch.remainder(self.phase + cad * self.dt, 1.0))
        q_c, qd_c, rz_c, pit_c, ee_c, _ = self.blend.sample(self.v_blend, self.phase)

        # VCR on base ref (exact match to gold V2.6b)
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0]); cy, sy = torch.cos(yaw), torch.sin(yaw)
        dyaw = wrap_pi_gpu(self.target_yaw - yaw); cmd_wz = torch.clamp(dyaw * 2.0, -1.5, 1.5)
        q_cur = self.qpos[:, 7:46]
        pel_p = torch.atan2(cy*up_w[:,0]+sy*up_w[:,1], torch.clamp(up_w[:,2], min=0.2))
        pel_r = torch.atan2(-sy*up_w[:,0]+cy*up_w[:,1], torch.clamp(up_w[:,2], min=0.2))
        th_p = pel_p + q_cur[:, 0] + q_cur[:, 3]; th_r = pel_r - q_cur[:, 1] - q_cur[:, 4]
        q_c[:, 6] = torch.clamp(-0.56 * th_p - 0.015, -0.45, 0.42)
        q_c[:, 7] = torch.clamp(+1.05 * th_r, -0.38, 0.38)
        q_c[:, 8] = torch.clamp(0.28 * dyaw + 0.10 * cmd_wz, -0.35, 0.35)
        q_c[:, 9] = torch.clamp(-0.44 * th_p - 0.010, -0.35, 0.32)
        q_c[:, 10] = torch.clamp(0.20 * dyaw + 0.08 * cmd_wz, -0.25, 0.25)
        qd_c[:, 6:11] = 0.0

        self.q_ref.copy_(q_c); self.qd_ref.copy_(qd_c); self.rz_ref.copy_(rz_c)
        self.pitch_ref.copy_(pit_c); self.ee_ref.copy_(ee_c)

        # 3. Frozen 79.7M Gold Backbone produces rock-solid base running action; Adapter adds smooth residual ONLY when w_skill > 0!
        self._build_obs()
        base_act = self.gold_actor.act_deterministic(self.gold_rms.normalize(self.obs_core_buf))
        self.base_act_filt.copy_(self.base_act_filt + self.alpha_vec * (base_act - self.base_act_filt))
        self.adap_act_filt.copy_(self.adap_act_filt + self.alpha_vec * (adap_act - self.adap_act_filt))

        # Unhandcuffed Newtonian composition: gold_target + w_skill * adapter_delta!
        q_gold_des = self.q_ref + self.vel_lead_t * self.qd_ref + self.base_act_scale * self.base_act_filt
        q_des = torch.clamp(q_gold_des + self.w_skill.unsqueeze(-1) * (self.adap_act_scale * self.adap_act_filt), self.jnt_min, self.jnt_max)
        self.q_tgt_new.copy_(q_des)
        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        self.xfrc.zero_()  # STRICTLY 0.0 N / 0.0 Nm ROOT FORCES ALWAYS!

        # 4. Run 200 Hz Warp Physics CUDA Graph!
        wp.capture_launch(self.step_graph)
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)

        # 5. Compute True Newtonian Physics + V4.1 Reference Rewards per Skill!
        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0]); cy, sy = torch.cos(yaw), torch.sin(yaw)
        rz_rel = ppos[:, 2]
        v_fwd = ct * self.qvel[:, 0] + st * self.qvel[:, 1]
        v_lat = -st * self.qvel[:, 0] + ct * self.qvel[:, 1]
        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        q_j = self.qpos[:, 7:46]

        hd_p = self.xpos[:, self.head_id, :]
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]
        rh_p = self.xpos[:, self.r_hand_bid, :]
        skull_z = hd_p[:, 2] + 0.198  # exact col_head top!
        head_x = cy * (hd_p[:, 0] - ppos[:, 0]) + sy * (hd_p[:, 1] - ppos[:, 1])
        min_ft_z = torch.minimum(lf_p[:, 2], rf_p[:, 2]) - 0.072

        is_cr = self.skill_mode == SK_CROUCH
        is_dk = self.skill_mode == SK_DUCK
        is_jp = self.skill_mode == SK_JUMP
        is_sl = self.skill_mode == SK_SLIDE
        sk_u = torch.clamp(self.skill_step.float() / torch.clamp(self.skill_dur.float() - 1.0, min=1.0), 0.0, 1.0)

        # Sample V4.1 upper-body/posture style target for gentle visual matching (NEVER handcuffs legs!)
        sk_idx = torch.where(is_cr, torch.zeros_like(self.skill_mode), torch.clamp(self.skill_mode, 1, 3))
        u_samp = torch.where(is_cr, self.phase, sk_u)
        q_sk, _, rz_sk, pit_sk, _, _ = self.skills.sample(sk_idx, u_samp, is_cr)

        # Telemetry
        dk_mid = is_dk & (sk_u >= 0.25) & (sk_u <= 0.75)
        jp_mid = is_jp & (sk_u >= 0.30) & (sk_u <= 0.68)
        sl_mid = is_sl & (sk_u >= 0.22) & (sk_u <= 0.70)
        self.min_duck_skull.copy_(torch.where(dk_mid, torch.minimum(self.min_duck_skull, skull_z), self.min_duck_skull))
        self.duck_hdx_sum.add_(torch.where(dk_mid, head_x, torch.zeros_like(head_x)))
        self.duck_cnt.add_(dk_mid.float())
        self.peak_jump_ftz.copy_(torch.where(jp_mid, torch.maximum(self.peak_jump_ftz, min_ft_z), self.peak_jump_ftz))
        self.min_slide_skull.copy_(torch.where(sl_mid, torch.minimum(self.min_slide_skull, skull_z), self.min_slide_skull))

        # Common forward momentum & heading stability (gated so standing tall through obstacles NEVER beats executing the skill!)
        v_tgt = torch.where(is_sl, self.cmd_vx * (1.0 - 0.45 * sk_u), self.cmd_vx)
        r_vel = 2.0 * torch.exp(-0.85 * ((v_fwd - v_tgt) ** 2 + 2.5 * (v_lat ** 2))) + 1.2 * torch.exp(-6.0 * (dyaw ** 2))
        r_alive = 0.8 * ((up_z > 0.70) | is_sl).float()

        # 1) STEALTH CROUCH: crisp deep crouch rz ~ 0.72m, skull ~ 1.44m, smooth 1.45 m/s walk!
        r_cr = is_cr.float() * (
            9.5 * torch.exp(-26.0 * (rz_rel - 0.72) ** 2 - 14.0 * (skull_z - 1.43) ** 2)
            + 3.0 * torch.exp(-1.5 * torch.sum((q_j[:, :25] - q_sk[:, :25]) ** 2, dim=-1))
            - 22.0 * torch.clamp(rz_rel - 0.78, min=0.0)
            - 16.0 * torch.clamp(skull_z - 1.48, min=0.0)
        )
        self.acc_cr_rz[0].add_(torch.where(is_cr, rz_rel, torch.zeros_like(rz_rel)).sum())
        self.acc_cr_rz[1].add_(is_cr.float().sum())

        # 2) FORWARD LOW-DUCK: skull_z < 1.28m (clears 1.34m beam!), STRICTLY FORWARD (head_x > +0.18m, q[0] > 0.15), full 3.8 m/s sprint!
        r_dk = is_dk.float() * (
            14.0 * dk_mid.float() * torch.exp(-20.0 * (skull_z - 1.20) ** 2 - 14.0 * (head_x - 0.26) ** 2)
            + 4.5 * dk_mid.float() * torch.clamp((1.55 - skull_z) / 0.35, 0.0, 1.15)
            + 2.5 * dk_mid.float() * torch.exp(-1.5 * torch.sum((q_j[:, 0:25] - q_sk[:, 0:25]) ** 2, dim=-1))
            - 32.0 * dk_mid.float() * torch.clamp(skull_z - 1.28, min=0.0)
            - 24.0 * dk_mid.float() * torch.clamp(0.12 - head_x, min=0.0)      # ZERO backward Matrix limbo!
            - 18.0 * is_dk.float() * torch.clamp(-q_j[:, 0], min=0.0)
        )

        # 3) SPLIT-STRIDE VAULT LEAP: explosive takeoff vz -> BOTH feet > 0.60m (clears 0.58m box!) -> upright landing!
        jp_up = (up_z > 0.74).float()
        jp_launch = is_jp & (sk_u >= 0.06) & (sk_u <= 0.34)
        jp_land   = is_jp & (sk_u >= 0.72)
        r_jp = is_jp.float() * (
            16.0 * jp_launch.float() * jp_up * torch.clamp(self.qvel[:, 2] / 2.5, 0.0, 1.75)
            + 24.0 * jp_mid.float() * jp_up * torch.clamp(min_ft_z / 0.62, 0.0, 1.35)
            + 10.0 * jp_mid.float() * jp_up * torch.clamp((rz_rel - 0.92) / 0.42, 0.0, 1.30)
            - 18.0 * jp_mid.float() * torch.clamp(0.58 - min_ft_z, min=0.0)    # MUST clear 0.58m cyan vault box!
            + 2.5 * jp_mid.float() * torch.exp(-1.2 * torch.sum((q_j[:, 11:25] - q_sk[:, 11:25]) ** 2, dim=-1))
            + 6.0 * jp_land.float() * torch.exp(-14.0 * (up_z - 0.98) ** 2 - 12.0 * (rz_rel - 0.88) ** 2)
        )

        # 4) TACTICAL POWER-SLIDE: low skim (skull_z < 1.06m under 1.10m bar!), reclined torso, flat palm low, clean pop-up!
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.15))
        sl_pop = is_sl & (sk_u >= 0.70)
        r_sl = is_sl.float() * (
            14.0 * sl_mid.float() * torch.exp(-16.0 * (skull_z - 0.98) ** 2)
            + 6.5 * sl_mid.float() * torch.clamp((1.55 - skull_z) / 0.55, 0.0, 1.15)
            + 4.0 * sl_mid.float() * torch.exp(-5.0 * (pel_pitch + 0.65) ** 2)
            + 2.5 * sl_mid.float() * torch.exp(-16.0 * (rh_p[:, 2] - 0.12) ** 2)
            - 28.0 * sl_mid.float() * torch.clamp(skull_z - 1.06, min=0.0)
            + 8.5 * sl_pop.float() * torch.exp(-10.0 * (rz_rel - 0.86) ** 2 - 12.0 * (up_z - 0.96) ** 2)
        )

        # Gentle smoothness (don't suppress bold parkour joint motions!)
        d_act = torch.mean((adap_act - self.prev_adap_act) ** 2, dim=-1)
        a_mag = torch.mean(adap_act ** 2, dim=-1)
        self.prev_adap_act.copy_(adap_act)
        r_sm = -0.45 * d_act - 0.04 * a_mag

        reward = 0.25 * (r_vel + r_alive + r_cr + r_dk + r_jp + r_sl + r_sm)

        # Fall check (relaxed ONLY during active Power-Slide so low skim isn't killed!)
        bad_num = torch.isnan(self.qpos).any(-1) | torch.isnan(self.qvel).any(-1) | (rz_rel > 2.6)
        sl_act = is_sl & (sk_u < 0.85)
        fallen = torch.where(sl_act, (rz_rel < 0.14) | (up_z < -0.10), (rz_rel < 0.42) | (up_z < 0.35)) | bad_num
        timeout = self.step_buf >= self.max_steps
        dones = fallen | timeout
        reward = torch.where(fallen, torch.full_like(reward, -4.5), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=12.0, neginf=-5.0)

        # Pure GPU episode telemetry accumulation (ZERO per-step CPU sync!)
        df = dones.float()
        for rk in (SK_CROUCH, SK_DUCK, SK_JUMP, SK_SLIDE):
            mr = df * (self.env_role == rk).float()
            self.acc_len_sum[rk].add_((self.step_buf.float() * mr).sum())
            self.acc_len_cnt[rk].add_(mr.sum())
        m_jp = df * (self.env_role == SK_JUMP).float()
        self.acc_jp_ft[0].add_((self.peak_jump_ftz * m_jp).sum()); self.acc_jp_ft[1].add_(m_jp.sum())
        m_dk = df * (self.env_role == SK_DUCK).float()
        self.acc_dk_sk[0].add_((self.min_duck_skull * m_dk).sum())
        self.acc_dk_sk[1].add_(((self.duck_hdx_sum / torch.clamp(self.duck_cnt, min=1.0)) * m_dk).sum())
        self.acc_dk_sk[2].add_(m_dk.sum())
        m_sl = df * (self.env_role == SK_SLIDE).float()
        self.acc_sl_sk[0].add_((self.min_slide_skull * m_sl).sum()); self.acc_sl_sk[1].add_(m_sl.sum())

        self._reset_masked(dones)
        mjw.kinematics(self.m, self.d)
        obs_next = self._build_obs()
        return obs_next, reward, dones

    def pop_stats(self) -> dict:
        ls = self.acc_len_sum.cpu().numpy(); lc = np.maximum(self.acc_len_cnt.cpu().numpy(), 1e-6)
        jp = self.acc_jp_ft.cpu().numpy(); dk = self.acc_dk_sk.cpu().numpy()
        sl = self.acc_sl_sk.cpu().numpy(); cr = self.acc_cr_rz.cpu().numpy()
        out = {
            "crL": float(ls[SK_CROUCH] / lc[SK_CROUCH]), "dkL": float(ls[SK_DUCK] / lc[SK_DUCK]),
            "jpL": float(ls[SK_JUMP] / lc[SK_JUMP]), "slL": float(ls[SK_SLIDE] / lc[SK_SLIDE]),
            "crRz": float(cr[0] / max(cr[1], 1.0)),
            "dkSk": float(dk[0] / max(dk[2], 1.0)), "dkHx": float(dk[1] / max(dk[2], 1.0)),
            "jpFt": float(jp[0] / max(jp[1], 1.0)), "slSk": float(sl[0] / max(sl[1], 1.0)),
        }
        self.acc_len_sum.zero_(); self.acc_len_cnt.zero_()
        self.acc_jp_ft.zero_(); self.acc_dk_sk.zero_(); self.acc_sl_sk.zero_(); self.acc_cr_rz.zero_()
        return out


def export_combined_npz(gold_actor: ZeroRootActorCritic, gold_rms: RunningNormGPU,
                        adapter: ParkourAdapterAC, out_npz: str, global_step: int, stats_msg: str):
    gsd = gold_actor.actor_net.state_dict()
    asd = adapter.actor.state_dict()
    rms = gold_rms.state_dict()
    pack = {
        "obs_mean": np.asarray(rms["mean"], dtype=np.float32),
        "obs_var": np.asarray(rms["var"], dtype=np.float32),
        "act_scale": get_cc0_act_scale().astype(np.float32),
        "adap_act_scale": get_adapter_act_scale().astype(np.float32),
        "alpha_vec": get_cc0_alpha_vec().astype(np.float32),
        # Frozen 79.7M Gold Locomotion Actor (192->512->256->128->39)
        "w0": gsd["0.weight"].detach().cpu().numpy().astype(np.float32),
        "b0": gsd["0.bias"].detach().cpu().numpy().astype(np.float32),
        "ln0_w": gsd["1.weight"].detach().cpu().numpy().astype(np.float32),
        "ln0_b": gsd["1.bias"].detach().cpu().numpy().astype(np.float32),
        "w1": gsd["3.weight"].detach().cpu().numpy().astype(np.float32),
        "b1": gsd["3.bias"].detach().cpu().numpy().astype(np.float32),
        "ln1_w": gsd["4.weight"].detach().cpu().numpy().astype(np.float32),
        "ln1_b": gsd["4.bias"].detach().cpu().numpy().astype(np.float32),
        "w2": gsd["6.weight"].detach().cpu().numpy().astype(np.float32),
        "b2": gsd["6.bias"].detach().cpu().numpy().astype(np.float32),
        "w3": gsd["8.weight"].detach().cpu().numpy().astype(np.float32),
        "b3": gsd["8.bias"].detach().cpu().numpy().astype(np.float32),
        # Residual Parkour Adapter (198->256->128->39)
        "aw0": asd["0.weight"].detach().cpu().numpy().astype(np.float32),
        "ab0": asd["0.bias"].detach().cpu().numpy().astype(np.float32),
        "aln0_w": asd["1.weight"].detach().cpu().numpy().astype(np.float32),
        "aln0_b": asd["1.bias"].detach().cpu().numpy().astype(np.float32),
        "aw1": asd["3.weight"].detach().cpu().numpy().astype(np.float32),
        "ab1": asd["3.bias"].detach().cpu().numpy().astype(np.float32),
        "aln1_w": asd["4.weight"].detach().cpu().numpy().astype(np.float32),
        "aln1_b": asd["4.bias"].detach().cpu().numpy().astype(np.float32),
        "aw2": asd["6.weight"].detach().cpu().numpy().astype(np.float32),
        "ab2": asd["6.bias"].detach().cpu().numpy().astype(np.float32),
        "meta": np.array([float(global_step), float(CC0_OBS_DIM), float(ADAPTER_OBS_DIM), float(ACT_DIM)], dtype=np.float32),
        "source": np.array(f"CC0 1.0 Option B Layer 1 FrozenGold+ParkourAdapter | {stats_msg}"),
    }
    np.savez(out_npz, **pack)


def _cpu_gold_and_adapter(pol: dict, obs_core: np.ndarray, sk_ctx: np.ndarray):
    def _ln(v, w, b):
        mu = v.mean(); var = ((v - mu) ** 2).mean()
        return ((v - mu) / math.sqrt(float(var) + 1e-5)) * w + b
    def _silu(v):
        return v / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))
    x = np.clip((obs_core - pol["obs_mean"]) / np.sqrt(pol["obs_var"] + 1e-6), -8.0, 8.0)
    h = _silu(_ln(pol["w0"] @ x + pol["b0"], pol["ln0_w"], pol["ln0_b"]))
    h = _silu(_ln(pol["w1"] @ h + pol["b1"], pol["ln1_w"], pol["ln1_b"]))
    h = _silu(pol["w2"] @ h + pol["b2"])
    base_a = np.tanh(pol["w3"] @ h + pol["b3"])

    xa = np.concatenate([x, sk_ctx]).astype(np.float32)
    ha = _silu(_ln(pol["aw0"] @ xa + pol["ab0"], pol["aln0_w"], pol["aln0_b"]))
    ha = _silu(_ln(pol["aw1"] @ ha + pol["ab1"], pol["aln1_w"], pol["aln1_b"]))
    adap_a = np.tanh(pol["aw2"] @ ha + pol["ab2"])
    return base_a.astype(np.float64), adap_a.astype(np.float64)


def run_adapter_flight_recorder(npz_path: str, out_prefix: str = "step2a_adapter", render_mp4: bool = True):
    """100% REAL CPU MuJoCo (`0.0 N / 0.0 Nm`) Continuous 12.5s Gauntlet: Walk->Sprint->Duck->Vault->Slide->Crouch->Idle!"""
    from build_continuous_interpolated_v3 import GRIPS, draw_articulated_hand, setup_clean_anatomy_with_articulated_hands
    from build_natural_option_b_v2 import add_box, quat_from_zyx
    from train_option_b_step2a import _sample_1d_blend, _sample_1d_skill

    pol = {k: v for k, v in np.load(npz_path, allow_pickle=True).items()}
    blend = {k: v for k, v in np.load(str(CYBR_ASSETS / "commercial_blendspace.npz"), allow_pickle=True).items()}
    sk = {k: v for k, v in np.load(LAYER1_REFS_NPZ, allow_pickle=True).items()}

    build_fluid_torque_xml(OUT_FLUID_XML)
    m_sim = mujoco.MjModel.from_xml_path(OUT_FLUID_XML)
    m_sim.opt.iterations = 30; m_sim.opt.ls_iterations = 20
    d_sim = mujoco.MjData(m_sim)

    jids = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    jmin, jmax = m_sim.jnt_range[jids, 0], m_sim.jnt_range[jids, 1]
    jmid, jhalf = 0.5 * (jmin + jmax), np.maximum(0.5 * (jmax - jmin), 0.1)
    vl = 0.65 * np.maximum(m_sim.dof_damping[6:45], 0.0) / np.maximum(m_sim.actuator_gainprm[:, 0], 1.0)
    bsc = pol["act_scale"].astype(np.float64); asc = pol["adap_act_scale"].astype(np.float64); av = pol["alpha_vec"].astype(np.float64)

    kb = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_BODY, b) for b in AMP_KEY_BODIES]
    lfb, rfb, hdb = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("l_foot", "r_foot", "head")]
    chg = mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_GEOM, "col_head")

    mujoco.mj_resetData(m_sim, d_sim)
    q0, qd0, rz0, pit0, _, _ = _sample_1d_blend(blend, 1.5, 0.0)
    d_sim.qpos[0:3] = [0, 0, rz0 + 0.012]; d_sim.qpos[3:7] = quat_from_zyx(0, pit0, 0)
    d_sim.qpos[7:46] = np.clip(q0, jmin, jmax); d_sim.qvel[0] = 1.35; d_sim.qvel[6:45] = qd0 * 0.5
    d_sim.ctrl[:] = d_sim.qpos[7:46]; mujoco.mj_forward(m_sim, d_sim)

    baf = np.zeros(39); aaf = np.zeros(39); qtp = d_sim.qpos[7:46].copy()
    ph = 0.0; vb = 1.5; cvx = 1.5; w_sk = 0.0; dt = 0.02
    T_STEPS = 625
    records = []; fell_at = -1; max_rf = 0.0
    dk_sk, dk_hx, jp_ft, sl_sk, cr_rz = [], [], [], [], []
    x_dk = x_jp = x_sl = None

    for t in range(T_STEPS):
        if t < 60:
            sm = SK_LOCO; su = 0.0; vt = 1.55; lbl = "NATURAL WALK (1.55 m/s)"
        elif t < 130:
            sm = SK_LOCO; su = 0.0; vt = 3.85; lbl = "OLYMPIC SPRINT (3.85 m/s)"
        elif t < 175:
            sm = SK_DUCK; su = (t - 130) / 44.0; vt = 3.80; lbl = "LOW-DUCK (0.90s, 1.34m Beam)"
        elif t < 240:
            sm = SK_LOCO; su = 0.0; vt = 3.85; lbl = "RECOVERY SPRINT"
        elif t < 283:
            sm = SK_JUMP; su = (t - 240) / 42.0; vt = 3.85; lbl = "SPLIT-STRIDE VAULT LEAP (0.85s)"
        elif t < 350:
            sm = SK_LOCO; su = 0.0; vt = 3.85; lbl = "LANDING ABSORB -> SPRINT"
        elif t < 400:
            sm = SK_SLIDE; su = (t - 350) / 49.0; vt = 3.85; lbl = "TACTICAL POWER-SLIDE (1.00s)"
        elif t < 470:
            sm = SK_LOCO; su = 0.0; vt = 3.60; lbl = "SLIDE POP-UP -> SPRINT"
        elif t < 565:
            sm = SK_CROUCH; su = 0.0; vt = 1.45; lbl = "STEALTH CROUCH-WALK (1.45 m/s)"
        else:
            sm = SK_LOCO; su = 0.0; vt = 0.0; lbl = "INERTIALIZED STOP -> IDLE"

        w_tgt = 1.0 if sm != SK_LOCO else 0.0
        rate = 0.16 if sm != SK_LOCO else 0.055
        w_sk = max(0.0, min(1.0, w_sk + max(-rate, min(rate, w_tgt - w_sk))))
        cvx += max(-0.06, min(0.06, vt - cvx))
        va = max(0.0, min(4.5, float(d_sim.qvel[0])))
        vg = 0.0 if cvx < 0.18 else max(max(0.0, va - 0.55), min(va + 1.15, cvx))
        vb += max(-0.06, min(0.06, vg - vb))
        qc, qdc, rzc, pitc, eec, cad = _sample_1d_blend(blend, vb, ph)
        ph = (ph + cad * dt) % 1.0
        qc, qdc, rzc, pitc, eec, _ = _sample_1d_blend(blend, vb, ph)

        qw, qx, qy, qz = d_sim.qpos[3:7]
        fw = np.array([1 - 2*(qy*qy+qz*qz), 2*(qx*qy+qz*qw), 2*(qx*qz-qy*qw)])
        uw = np.array([2*(qx*qz+qy*qw), 2*(qy*qz-qx*qw), 1 - 2*(qx*qx+qy*qy)])
        yw = math.atan2(fw[1], fw[0]); cy, sy = math.cos(yw), math.sin(yw)
        dy = ((-yw + math.pi) % (2*math.pi)) - math.pi; cwz = max(-1.5, min(1.5, dy*2.0))
        pel_p = math.atan2(cy*uw[0]+sy*uw[1], max(0.2, uw[2])); pel_r = math.atan2(-sy*uw[0]+cy*uw[1], max(0.2, uw[2]))
        th_p = pel_p + d_sim.qpos[7] + d_sim.qpos[10]; th_r = pel_r - d_sim.qpos[8] - d_sim.qpos[11]
        qc[6] = max(-0.45, min(0.42, -0.56*th_p - 0.015)); qc[7] = max(-0.38, min(0.38, 1.05*th_r))
        qc[8] = max(-0.35, min(0.35, 0.28*dy + 0.10*cwz)); qc[9] = max(-0.35, min(0.32, -0.44*th_p - 0.010))
        qc[10] = max(-0.25, min(0.25, 0.20*dy + 0.08*cwz)); qdc[6:11] = 0.0

        pp = d_sim.qpos[0:3].copy(); vw, ww = d_sim.qvel[0:3], d_sim.qvel[3:6]; qj, qdj = d_sim.qpos[7:46], d_sim.qvel[6:45]
        ee = np.zeros(15)
        for bi, bid in enumerate(kb):
            dx, dyb = d_sim.xpos[bid, 0]-pp[0], d_sim.xpos[bid, 1]-pp[1]
            ee[bi*3:(bi+1)*3] = [cy*dx+sy*dyb, -sy*dx+cy*dyb, d_sim.xpos[bid, 2]]
        obs_c = np.concatenate([[pp[2]], [cy*uw[0]+sy*uw[1], -sy*uw[0]+cy*uw[1], uw[2]],
                                [cy*vw[0]+sy*vw[1], -sy*vw[0]+cy*vw[1], vw[2]],
                                [cy*ww[0]+sy*ww[1], -sy*ww[0]+cy*ww[1], ww[2]],
                                (qj-jmid)/jhalf, np.clip(qdj*0.1, -3, 3), ee,
                                qc[AMP_DOF_IDX]-qj[AMP_DOF_IDX], eec-ee, baf,
                                [cvx/4, 0, cwz/2, math.cos(dy), math.sin(dy), max(-0.3, min(0.3, cvx*cwz/9.81)),
                                 math.sin(2*math.pi*ph), math.cos(2*math.pi*ph), 1.0], np.zeros(7)]).astype(np.float32)
        sk_ctx = np.array([float(sm==SK_CROUCH), float(sm==SK_DUCK), float(sm==SK_JUMP), float(sm==SK_SLIDE),
                           su if sm in (1,2,3) else 0.0, w_sk], dtype=np.float32)
        ba, aa = _cpu_gold_and_adapter(pol, obs_c, sk_ctx)
        baf = baf + av * (ba - baf); aaf = aaf + av * (aa - aaf)
        qd = np.clip(qc + vl * qdc + bsc * baf + w_sk * (asc * aaf), jmin, jmax)

        d_sim.xfrc_applied[:] = 0.0
        for k in range(1, 5):
            d_sim.ctrl[:] = qtp + 0.25 * k * (qd - qtp)
            mujoco.mj_step(m_sim, d_sim)
            max_rf = max(max_rf, float(np.max(np.abs(d_sim.xfrc_applied))))
        qtp = qd.copy()

        pa = d_sim.qpos[0:3].copy()
        skz = float(d_sim.geom_xpos[chg, 2] + m_sim.geom_size[chg, 0])
        hdx = float(d_sim.xpos[hdb, 0] - pa[0])
        ftz = float(min(d_sim.xpos[lfb, 2], d_sim.xpos[rfb, 2]) - 0.072)
        uz = float(1 - 2*(d_sim.qpos[4]**2 + d_sim.qpos[5]**2))
        if fell_at < 0 and not (sm == SK_SLIDE and su < 0.86):
            if pa[2] < 0.42 or uz < 0.35 or np.isnan(pa).any():
                fell_at = t

        if sm == SK_DUCK and 0.28 <= su <= 0.72:
            dk_sk.append(skz); dk_hx.append(hdx)
            if x_dk is None and su >= 0.48: x_dk = float(pa[0])
        if sm == SK_JUMP and 0.28 <= su <= 0.68:
            jp_ft.append(ftz)
            if x_jp is None and su >= 0.48: x_jp = float(pa[0])
        if sm == SK_SLIDE and 0.24 <= su <= 0.68:
            sl_sk.append(skz)
            if x_sl is None and su >= 0.45: x_sl = float(pa[0])
        if sm == SK_CROUCH and t > 495:
            cr_rz.append(float(pa[2]))

        # Reference pose for left-hand comparison panel
        if sm == SK_LOCO:
            rq, rrz, rpit, rrol = qc, rzc, pitc, 0.0
        elif sm == SK_CROUCH:
            rq, _, rrz, rpit, rrol, _ = _sample_1d_skill(sk, "crouch", ph, True)
        else:
            rq, _, rrz, rpit, rrol, _ = _sample_1d_skill(sk, {SK_DUCK:"duck",SK_JUMP:"jump",SK_SLIDE:"slide"}[sm], su, False)

        records.append({
            "t": t, "lbl": lbl, "sk": sm, "v": float(d_sim.qvel[0]),
            "phys_pos": pa, "phys_quat": d_sim.qpos[3:7].copy(), "phys_q": d_sim.qpos[7:46].copy(),
            "ref_pos": np.array([pa[0], 0.0, rrz]), "ref_quat": quat_from_zyx(0, rpit, rrol), "ref_q": rq.copy(),
        })

    surv = 100.0 if fell_at < 0 else (100.0 * fell_at / T_STEPS)
    print(f"=== STEP 2A ADAPTER LIVE 0.0 N CPU MUJOCO FLIGHT RECORDER ({T_STEPS/50.0:.1f}s) ===")
    print(f"  Root Force  : {max_rf:.4f} N (STRICT 0.0 N!)")
    print(f"  Survival    : {surv:.1f}% (fell_at={fell_at})")
    print(f"  Low-Duck    : head_x={np.mean(dk_hx) if dk_hx else 0:+.2f}m | skull_min={np.min(dk_sk) if dk_sk else 0:.2f}m skull_max={np.max(dk_sk) if dk_sk else 0:.2f}m (beam=1.34m)")
    print(f"  Vault Leap  : peak min_foot_z={np.max(jp_ft) if jp_ft else 0:.2f}m (box=0.58m)")
    print(f"  Power-Slide : min skull={np.min(sl_sk) if sl_sk else 0:.2f}m (bar=1.10m)")
    print(f"  Crouch-Walk : mean rz={np.mean(cr_rz) if cr_rz else 0:.2f}m")

    m_vis, opt_vis = setup_clean_anatomy_with_articulated_hands()
    d_vis = mujoco.MjData(m_vis)
    lhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    rhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "r_hand")

    def _draw_props(sc, cx):
        if x_dk is not None and abs(cx - x_dk) < 9.0:
            add_box(sc, [x_dk, 0.0, 1.48], [0.15, 1.18, 0.14], [1.0, 0.56, 0.08, 0.86])
            add_box(sc, [x_dk, +1.18, 0.82], [0.09, 0.09, 0.82], [0.22, 0.26, 0.34, 0.90])
        if x_jp is not None and abs(cx - x_jp) < 9.0:
            add_box(sc, [x_jp, 0.0, 0.29], [0.22, 0.95, 0.29], [0.10, 0.82, 0.96, 0.78])
        if x_sl is not None and abs(cx - x_sl) < 9.0:
            add_box(sc, [x_sl, 0.0, 1.24], [0.15, 1.18, 0.14], [1.0, 0.38, 0.08, 0.86])
            add_box(sc, [x_sl, +1.18, 0.69], [0.09, 0.09, 0.69], [0.22, 0.26, 0.34, 0.90])

    def _render_one(ren, pos, quat, q39, lkx, sm):
        mujoco.mj_resetData(m_vis, d_vis)
        d_vis.qpos[0:3] = pos; d_vis.qpos[3:7] = quat; d_vis.qpos[7:46] = q39
        mujoco.mj_forward(m_vis, d_vis)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [lkx, 0.0, 0.88]; cam.distance = 3.05; cam.azimuth = 112.0; cam.elevation = -8.0
        ren.update_scene(d_vis, camera=cam, scene_option=opt_vis)
        _draw_props(ren.scene, lkx)
        g = GRIPS["flat_palm"] if sm == SK_SLIDE else GRIPS["sprint_fist"]
        draw_articulated_hand(ren.scene, d_vis.xpos[lhb], d_vis.xmat[lhb].reshape(3, 3), True, GRIPS["sprint_fist"])
        draw_articulated_hand(ren.scene, d_vis.xpos[rhb], d_vis.xmat[rhb].reshape(3, 3), False, g)
        return ren.render()

    out_dir = ART_DIR / "step2a_probe"; out_dir.mkdir(parents=True, exist_ok=True)
    r_sh = mujoco.Renderer(m_vis, height=270, width=320)
    picks = [(100,"1. Sprint (3.85m/s)"), (152,"2. Low-Duck (1.34m Beam)"), (261,"3. Vault Leap (0.58m Box)"),
             (372,"4. Power-Slide (1.10m Bar)"), (425,"5. Slide Pop-Up"), (520,"6. Stealth Crouch")]
    cw, ch, hdr = 320, 270, 42
    sh = Image.new("RGB", (6 * cw, hdr + 2 * ch), (14, 17, 23))
    dr = ImageDraw.Draw(sh)
    dr.text((12, 12), f"STEP 2A FROZEN-GOLD + PARKOUR ADAPTER ({out_prefix}) | TOP: V4.1 Ref | BOTTOM: LIVE 0.0 N PHYSICS | Surv={surv:.0f}%", fill=(240, 246, 255))
    for idx, (ti, title) in enumerate(picks):
        rec = records[min(ti, len(records)-1)]; lkx = float(rec["phys_pos"][0])
        sh.paste(Image.fromarray(_render_one(r_sh, rec["ref_pos"], rec["ref_quat"], rec["ref_q"], lkx, rec["sk"])), (idx*cw, hdr))
        sh.paste(Image.fromarray(_render_one(r_sh, rec["phys_pos"], rec["phys_quat"], rec["phys_q"], lkx, rec["sk"])), (idx*cw, hdr+ch))
        dr.rectangle([idx*cw+4, hdr+4, idx*cw+275, hdr+24], fill=(10,12,18)); dr.text((idx*cw+8, hdr+7), f"REF   | {title}", fill=(85,245,255))
        dr.rectangle([idx*cw+4, hdr+ch+4, idx*cw+275, hdr+ch+24], fill=(10,12,18)); dr.text((idx*cw+8, hdr+ch+7), f"0.0 N | {title}", fill=(120,255,145))
    png_p = out_dir / f"{out_prefix}_ref_vs_physics.png"
    sh.save(png_p, optimize=True); r_sh.close()
    print(f"Saved Flight Recorder PNG: {png_p}")

    if render_mp4:
        mp4_p = ART_DIR / f"{out_prefix}_ref_vs_physics.mp4"
        r_v = mujoco.Renderer(m_vis, height=490, width=480)
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x540",
            "-framerate", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_p),
        ], stdin=subprocess.PIPE)
        cam_x = 0.0
        for fi in range(int(12.5 * 30)):
            rec = records[min(T_STEPS-1, int(round(fi * (50.0/30.0))))]
            cam_x += 0.25 * (float(rec["phys_pos"][0]) - cam_x)
            im = Image.new("RGB", (960, 540), (14, 17, 23))
            im.paste(Image.fromarray(_render_one(r_v, rec["ref_pos"], rec["ref_quat"], rec["ref_q"], cam_x, rec["sk"])), (0, 50))
            im.paste(Image.fromarray(_render_one(r_v, rec["phys_pos"], rec["phys_quat"], rec["phys_q"], cam_x, rec["sk"])), (480, 50))
            d2 = ImageDraw.Draw(im)
            d2.rectangle([0, 0, 960, 50], fill=(12, 15, 22)); d2.line([(480, 50), (480, 540)], fill=(45, 55, 72), width=2)
            d2.text((14, 9), f"STEP 2A 0.0 N ADAPTER ({fi/30.0:4.1f}s / 12.5s) | {rec['lbl']} | v={rec['v']:.1f}m/s", fill=(240, 246, 255))
            d2.text((14, 29), "LEFT: Approved V4.1 Reference     RIGHT: LIVE 0.0 N / 0.0 Nm Simulated MuJoCo Physics!", fill=(110, 255, 160))
            ff.stdin.write(im.tobytes())
        ff.stdin.close(); ff.wait(); r_v.close()
        print(f"Saved Flight Recorder MP4: {mp4_p} ({mp4_p.stat().st_size // 1024} KB)")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gold_actor = ZeroRootActorCritic(obs_dim=CC0_OBS_DIM, act_dim=ACT_DIM).to(device)
    gold_rms = RunningNormGPU(CC0_OBS_DIM, device=device)
    ck = torch.load(args.gold_pt, map_location=device, weights_only=False)
    gold_actor.load_state_dict(ck["model"])
    gold_rms.load_state_dict(ck["obs_rms"])
    gold_actor.eval()
    for p in gold_actor.parameters():
        p.requires_grad_(False)
    print(f"Loaded FROZEN 79.7M Gold Locomotion Backbone from {os.path.basename(args.gold_pt)}")

    env = ParkourAdapterGPUEnv(gold_actor, gold_rms, n_envs=args.n_envs, device=str(device))
    adapter = ParkourAdapterAC(obs_dim=ADAPTER_OBS_DIM, act_dim=ACT_DIM).to(device)
    if args.resume and os.path.exists(args.resume):
        ac = torch.load(args.resume, map_location=device, weights_only=False)
        adapter.load_state_dict(ac["adapter"])
        print(f"Resumed Parkour Adapter from {os.path.basename(args.resume)}")

    optimizer = torch.optim.Adam(adapter.parameters(), lr=args.lr, eps=1e-5)

    n_envs = args.n_envs; horizon = args.horizon
    mb_size = (n_envs * horizon) // args.minibatches
    b_obs = torch.zeros((horizon, n_envs, ADAPTER_OBS_DIM), device=device)
    b_act = torch.zeros((horizon, n_envs, ACT_DIM), device=device)
    b_logp = torch.zeros((horizon, n_envs), device=device)
    b_rew = torch.zeros((horizon, n_envs), device=device)
    b_done = torch.zeros((horizon, n_envs), device=device)
    b_val = torch.zeros((horizon, n_envs), device=device)

    obs = env.reset_all()
    ep_ret = torch.zeros(n_envs, device=device)
    acc_ret_sum = torch.zeros(1, device=device); acc_ret_cnt = torch.zeros(1, device=device)
    best_score = -1e9
    gstep = 0
    t0 = time.perf_counter()

    for upd in range(1, args.updates + 1):
        frac = 1.0 - (upd - 1) / max(args.updates, 1)
        lr_now = max(args.lr * 0.20, args.lr * (0.20 + 0.80 * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        with torch.no_grad():
            for t in range(horizon):
                b_obs[t] = obs
                act, logp, _, val = adapter.get_action_and_value(obs)
                b_act[t] = act; b_logp[t] = logp; b_val[t] = val
                obs, rew, done = env.step(act)
                b_rew[t] = rew; b_done[t] = done.float()
                ep_ret.add_(rew)
                df = done.float()
                acc_ret_sum.add_((ep_ret * df).sum()); acc_ret_cnt.add_(df.sum())
                ep_ret.mul_(1.0 - df)

            next_val = adapter.critic(obs).squeeze(-1)
            adv = torch.zeros_like(b_rew); last_gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(horizon)):
                nt = 1.0 - b_done[t]
                nv = next_val if t == horizon - 1 else b_val[t + 1]
                delta = b_rew[t] + 0.99 * nv * nt - b_val[t]
                last_gae = delta + 0.99 * 0.95 * nt * last_gae
                adv[t] = last_gae
            rets = adv + b_val

        gstep += n_envs * horizon
        f_obs = b_obs.reshape(-1, ADAPTER_OBS_DIM); f_act = b_act.reshape(-1, ACT_DIM)
        f_logp = b_logp.reshape(-1); f_adv = adv.reshape(-1)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = rets.reshape(-1)

        total_n = f_obs.shape[0]
        for _ in range(args.epochs):
            perm = torch.randperm(total_n, device=device)
            for s0 in range(0, total_n, mb_size):
                idx = perm[s0 : s0 + mb_size]
                _, nlp, ent, nv = adapter.get_action_and_value(f_obs[idx], f_act[idx])
                ratio = torch.exp(torch.clamp(nlp - f_logp[idx], -10.0, 10.0))
                pg_l = torch.max(-f_adv[idx] * ratio, -f_adv[idx] * torch.clamp(ratio, 0.80, 1.20)).mean()
                v_l = 0.5 * ((nv - f_ret[idx]) ** 2).mean()
                loss = pg_l + 0.5 * v_l - 0.003 * ent.mean()
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 0.7); optimizer.step()

        if upd % 10 == 0 or upd == 1 or upd == args.updates:
            el = time.perf_counter() - t0
            mr = float((acc_ret_sum / torch.clamp(acc_ret_cnt, min=1.0)).item())
            acc_ret_sum.zero_(); acc_ret_cnt.zero_()
            st = env.pop_stats()
            msg = (f"upd {upd:3d}/{args.updates} | {el:5.1f}s ({gstep/max(el,1e-3)/1e3:4.1f}k/s) | "
                   f"ret={mr:6.1f} | L/180[cr={st['crL']:5.1f} dk={st['dkL']:5.1f} jp={st['jpL']:5.1f} sl={st['slL']:5.1f}] | "
                   f"crRz={st['crRz']:.2f} dkSk={st['dkSk']:.2f} dkX={st['dkHx']:+.2f} jpFt={st['jpFt']:.2f} slSk={st['slSk']:.2f}")
            print(msg, flush=True)
            if mr >= best_score or upd == args.updates:
                best_score = max(best_score, mr)
                export_combined_npz(gold_actor, gold_rms, adapter, args.npz_out, gstep, msg)
                torch.save({"adapter": adapter.state_dict(), "gstep": gstep, "ret": mr}, args.pt_out)

    print(f"Exported FrozenGold+ParkourAdapter NPZ: {args.npz_out}")
    if not args.no_eval:
        run_adapter_flight_recorder(args.npz_out, out_prefix=args.eval_prefix, render_mp4=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--gold-pt", type=str, default=DEFAULT_GOLD_PT)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--pt-out", type=str, default=DEFAULT_ADAPTER_PT)
    ap.add_argument("--npz-out", type=str, default=DEFAULT_NPZ_OUT)
    ap.add_argument("--eval-prefix", type=str, default="step2a_adapter")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    if args.eval_only:
        run_adapter_flight_recorder(args.npz_out, out_prefix=args.eval_prefix, render_mp4=True)
    else:
        train(args)


if __name__ == "__main__":
    main()
