"""
CYBR MOTION — Phase 2 Strict CC0 1.0 Zero-Root-Force (`0.0 N / 0.0 Nm`) GPU PPO + Rich AMP Trainer.

Trains a neural active-ragdoll locomotion policy on consumer NVIDIA GPUs (RTX 4060+) using
EXCLUSIVELY strict CC0 1.0 motion capture (`assets/commercial_blendspace.npz` — Quaternius / KinemIQ CC0):
  - ZERO LAFAN1, ZERO CMU, ZERO 100STYLE, ZERO Mixamo!
  - ZERO invisible pelvis forces (`0.0 N / 0.0 Nm` root forces — 100% real internal joint torques + GRF!)
  - Exports pure uncompressed float32 weights (`assets/cc0_zero_root_policy.npz`, ~1.0 MB) for
    zero-PyTorch runtime inference in BOTH Python (`cybr_motion`) and C++20 (`NativeCpp`)!
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
PY_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.paths import ASSETS_DIR
from cc0_gpu_env import (
    ACT_DIM,
    AMP_WINDOW_DIM,
    CC0_OBS_DIM,
    CC0ZeroRootGPUEnv,
    MultiFrameAMPDiscriminator,
    RunningNormGPU,
    get_cc0_act_scale,
    get_cc0_alpha_vec,
)

DEFAULT_PT_OUT = os.path.join(ASSETS_DIR, "..", "training", "checkpoints", "cc0_zero_root_v2_omni_terrain.pt")
DEFAULT_NPZ_OUT = os.path.join(ASSETS_DIR, "cc0_zero_root_policy.npz")


def load_warmstart_state_dict(model: nn.Module, src_sd: dict) -> bool:
    """Load exact or partial input-expanded (e.g. 185->192 obs_dim) weights cleanly (zero-init new input columns)."""
    dst_sd = model.state_dict()
    expanded = False
    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            continue
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            dst_t.copy_(src_t)
        elif src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] < dst_t.shape[1]:
            dst_t.zero_()
            dst_t[:, : src_t.shape[1]].copy_(src_t)
            expanded = True
    model.load_state_dict(dst_sd)
    return expanded


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class ZeroRootActorCritic(nn.Module):
    """512->256->128 SiLU Actor-Critic for zero-root-force CC0 active-ragdoll locomotion."""

    def __init__(self, obs_dim: int = CC0_OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor_net = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 512)),
            nn.LayerNorm(512),
            nn.SiLU(),
            _ortho(nn.Linear(512, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.SiLU(),
            _ortho(nn.Linear(128, act_dim), std=0.02),
        )
        self.critic_net = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 512)),
            nn.LayerNorm(512),
            nn.SiLU(),
            _ortho(nn.Linear(512, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.SiLU(),
            _ortho(nn.Linear(128, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.45))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        x_safe = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        mean = torch.nan_to_num(torch.tanh(self.actor_net(x_safe)), nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.exp(torch.clamp(torch.nan_to_num(self.log_std, nan=-1.5), -2.8, -0.60)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        if action is None:
            action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = torch.nan_to_num(self.critic_net(x_safe).squeeze(-1), nan=0.0, posinf=200.0, neginf=-200.0)
        return action, logp, ent, val

    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(x))


def export_zero_root_policy_npz(
    model: ZeroRootActorCritic,
    obs_norm: RunningNormGPU,
    out_npz: str = DEFAULT_NPZ_OUT,
    global_step: int = 0,
    recent_ret: float = 0.0,
    recent_len: float = 0.0,
):
    """Export pure uncompressed float32 actor + running normalizer to NPZ for zero-PyTorch Python & C++20 inference!"""
    sd = model.actor_net.state_dict()
    rms = obs_norm.state_dict()
    pack = {
        "obs_mean": np.asarray(rms["mean"], dtype=np.float32),
        "obs_var": np.asarray(rms["var"], dtype=np.float32),
        "act_scale": get_cc0_act_scale().astype(np.float32),
        "alpha_vec": get_cc0_alpha_vec().astype(np.float32),
        "w0": sd["0.weight"].detach().cpu().numpy().astype(np.float32),
        "b0": sd["0.bias"].detach().cpu().numpy().astype(np.float32),
        "ln0_w": sd["1.weight"].detach().cpu().numpy().astype(np.float32),
        "ln0_b": sd["1.bias"].detach().cpu().numpy().astype(np.float32),
        "w1": sd["3.weight"].detach().cpu().numpy().astype(np.float32),
        "b1": sd["3.bias"].detach().cpu().numpy().astype(np.float32),
        "ln1_w": sd["4.weight"].detach().cpu().numpy().astype(np.float32),
        "ln1_b": sd["4.bias"].detach().cpu().numpy().astype(np.float32),
        "w2": sd["6.weight"].detach().cpu().numpy().astype(np.float32),
        "b2": sd["6.bias"].detach().cpu().numpy().astype(np.float32),
        "w3": sd["8.weight"].detach().cpu().numpy().astype(np.float32),
        "b3": sd["8.bias"].detach().cpu().numpy().astype(np.float32),
        "meta": np.array([float(global_step), float(recent_ret), float(recent_len), float(CC0_OBS_DIM), float(ACT_DIM)], dtype=np.float32),
        "source": np.array(
            "CYBR MOTION Phase 2 V2 Zero-Root-Force RL (192-D Omni+Stairs+Weapon) trained strictly on CC0 1.0 "
            "(Riglet et al. 2024 Vicon Optical + Lencioni et al. 2019 Clinical Optical Stairs + Quaternius/KinemIQ)"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    # Uncompressed np.savez so C++20 zero-dependency loadNpzFloat32 reads it in <1 ms!
    np.savez(out_npz, **pack)
    return out_npz


def train_cc0_zero_root(
    total_steps: int = 24_000_000,
    n_envs: int = 2048,
    rollout_steps: int = 24,
    lr: float = 3.0e-4,
    amp_weight: float = 0.85,
    out_pt: str = DEFAULT_PT_OUT,
    out_npz: str = DEFAULT_NPZ_OUT,
    resume: str | None = None,
    no_std_bump: bool = False,
    no_warmup: bool = False,
):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    env = CC0ZeroRootGPUEnv(n_envs=n_envs, device="cuda", eval_mode=False, max_steps=300)
    obs_raw, _ = env.reset_all()

    model = ZeroRootActorCritic(CC0_OBS_DIM, ACT_DIM).to(device)
    obs_norm = RunningNormGPU(CC0_OBS_DIM, device=device)
    amp_disc = MultiFrameAMPDiscriminator(input_dim=AMP_WINDOW_DIM, hidden_dim=256, device=device)

    start_step = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        expanded = load_warmstart_state_dict(model, ck["model"])
        obs_norm.load_state_dict(ck["obs_rms"])
        if expanded:
            with torch.no_grad():
                model.log_std.data.clamp_(min=-1.35)
        elif not no_std_bump:
            with torch.no_grad():
                model.log_std.data[:25].clamp_(min=-1.30)
        if "amp_disc" in ck:
            amp_disc.load_state_dict(ck["amp_disc"])
            if "amp_norm" in ck:
                amp_disc.norm.load_state_dict(ck["amp_norm"])
        start_step = int(ck.get("global_step", 0))
        tag = " (expanded 185->192 obs warm-start!)" if expanded else ""
        print(f"Resumed strict CC0 Zero-Root RL from {resume} @ step {start_step:,}{tag}", flush=True)

    actor_params = list(model.actor_net.parameters()) + [model.log_std]
    critic_params = list(model.critic_net.parameters())
    opt_actor = torch.optim.AdamW(actor_params, lr=lr, eps=1e-5, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic_params, lr=lr * 3.0, eps=1e-5, weight_decay=1e-4)
    opt_amp = torch.optim.Adam(amp_disc.parameters(), lr=5.0e-5, betas=(0.5, 0.999))

    batch_size = n_envs * rollout_steps
    mb_size = min(8192, max(2048, batch_size // 6))
    num_updates = max(1, total_steps // batch_size)

    obs_buf = torch.zeros((rollout_steps, n_envs, CC0_OBS_DIM), device=device)
    act_buf = torch.zeros((rollout_steps, n_envs, ACT_DIM), device=device)
    logp_buf = torch.zeros((rollout_steps, n_envs), device=device)
    val_buf = torch.zeros((rollout_steps, n_envs), device=device)
    rew_buf = torch.zeros((rollout_steps, n_envs), device=device)
    done_buf = torch.zeros((rollout_steps, n_envs), device=device)
    amp_buf = torch.zeros((rollout_steps, n_envs, AMP_WINDOW_DIM), device=device)
    amp_mask_roll = torch.zeros((rollout_steps, n_envs), device=device)

    obs_norm.update(obs_raw)
    obs = obs_norm.normalize(obs_raw)
    ep_ret = torch.zeros(n_envs, device=device)
    ep_len = torch.zeros(n_envs, device=device)
    recent_ret = 0.0
    recent_len = 0.0
    best_score = -1e9
    global_step = start_step
    t_wall0 = time.perf_counter()

    print(
        f"=== CYBR MOTION Phase 2: STRICT CC0 1.0 Zero-Root-Force (0.0 N / 0.0 Nm) GPU PPO+AMP ===\n"
        f"  n_envs={n_envs} | batch={batch_size:,} | mb={mb_size} | updates={num_updates} | target={total_steps:,} steps",
        flush=True,
    )

    critic_warmup = 0 if no_warmup else (10 if (resume and os.path.exists(resume)) else 0)
    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / num_updates
        cur_lr = max(lr * frac, 2.5e-5)
        opt_actor.param_groups[0]["lr"] = 0.0 if update <= critic_warmup else cur_lr
        opt_critic.param_groups[0]["lr"] = max(cur_lr * 3.0, 2.5e-4 if update <= critic_warmup else 0.0)

        t_u0 = time.perf_counter()
        done_cnt_t = torch.zeros((), device=device)
        sum_ret_t = torch.zeros((), device=device)
        sum_len_t = torch.zeros((), device=device)

        for t in range(rollout_steps):
            obs_buf[t] = obs
            with torch.no_grad():
                action, logp, _, val = model.get_action_and_value(obs)

            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = val

            nxt_raw, task_rew, dones, amp_win = env.step(action)
            amp_buf[t] = amp_win
            amp_mask_roll[t] = env.amp_mask_buf

            if amp_weight > 0.0:
                r_amp = amp_disc.predict_reward(amp_win)
                tot_rew = task_rew + amp_weight * r_amp * env.amp_mask_buf
            else:
                tot_rew = task_rew

            rew_buf[t] = tot_rew
            done_buf[t] = dones.float()

            ep_ret.add_(tot_rew)
            ep_len.add_(1.0)
            df = dones.float()
            done_cnt_t.add_(df.sum())
            sum_ret_t.add_((ep_ret * df).sum())
            sum_len_t.add_((ep_len * df).sum())
            ep_ret.mul_(1.0 - df)
            ep_len.mul_(1.0 - df)

            obs_norm.update(nxt_raw)
            obs = obs_norm.normalize(nxt_raw)
            global_step += n_envs
            # Sync every step so Windows WDDM never queues >2s of async GPU work alongside other desktop/engine apps!
            torch.cuda.synchronize()

        with torch.no_grad():
            next_val = model.critic_net(obs).squeeze(-1)
            adv = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(n_envs, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(rollout_steps)):
                non_term = 1.0 - done_buf[t]
                nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * non_term - val_buf[t]
                last_gae = delta + gamma * lam * non_term * last_gae
                adv[t] = last_gae
            returns = adv + val_buf

        b_obs = obs_buf.reshape(-1, CC0_OBS_DIM)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for _ in range(3):
            perm = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb_size):
                mb = perm[s0 : s0 + mb_size]
                _, new_lp, ent, new_v = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(torch.clamp(new_lp - b_logp[mb], -8.0, 8.0))
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 0.80, 1.20)
                pg_loss = torch.max(pg1, pg2).mean()
                actor_loss = pg_loss - 0.0005 * ent.mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()

                if update > critic_warmup and torch.isfinite(actor_loss):
                    opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, 0.6)
                    opt_actor.step()

                if torch.isfinite(v_loss):
                    opt_critic.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 0.8)
                    opt_critic.step()

        torch.cuda.synchronize()

        amp_acc = 0.5
        if amp_weight > 0.0:
            pol_all = amp_buf.reshape(-1, AMP_WINDOW_DIM)
            mask_flat = amp_mask_roll.reshape(-1) > 0.5
            pol_elig = pol_all[mask_flat] if int(mask_flat.sum().item()) > 256 else pol_all
            amp_bs = min(2048, pol_elig.shape[0])
            p_idx = torch.randint(0, pol_elig.shape[0], (amp_bs,), device=device)
            pol_x = pol_elig[p_idx]
            exp_x = env.blend.sample_amp_windows(amp_bs)
            with torch.no_grad():
                d_e = amp_disc.forward(exp_x, update_norm=False)
                d_p = amp_disc.forward(pol_x, update_norm=False)
                cur_acc = 0.5 * (float((d_e > 0).float().mean().item()) + float((d_p < 0).float().mean().item()))
            if cur_acc < 0.84 or (update % 5 == 0):
                d_loss, amp_acc = amp_disc.compute_loss(exp_x, pol_x, gp_weight=15.0)
                opt_amp.zero_grad(set_to_none=True)
                d_loss.backward()
                nn.utils.clip_grad_norm_(amp_disc.parameters(), 1.0)
                opt_amp.step()
            else:
                amp_acc = cur_acc

        dt_u = time.perf_counter() - t_u0
        sps = batch_size / max(dt_u, 1e-6)

        if update % 10 == 0 or update == num_updates:
            dc = float(done_cnt_t.item())
            if dc > 0:
                recent_ret = float(sum_ret_t.item()) / dc
                recent_len = float(sum_len_t.item()) / dc
            spd = float(torch.hypot(env.qvel[:, 0], env.qvel[:, 1]).mean().item())
            ct_m, st_m = torch.cos(env.target_yaw), torch.sin(env.target_yaw)
            vf_m = ct_m * env.qvel[:, 0] + st_m * env.qvel[:, 1]
            vl_m = -st_m * env.qvel[:, 0] + ct_m * env.qvel[:, 1]
            v_err = float(torch.hypot(vf_m - env.cmd_vx, vl_m - env.cmd_vy).mean().item())
            rz = float(env.qpos[:, 2].mean().item())
            st_m = env.is_stair_env
            st_x = float(env.qpos[st_m, 0].mean().item()) if bool(st_m.any()) else 0.0
            st_z = float(env.qpos[st_m, 2].max().item()) if bool(st_m.any()) else 0.0
            r_amp_mean = float(amp_disc.predict_reward(amp_buf[-1]).mean().item())
            print(
                f"[{update:4d}/{num_updates}] step={global_step:10,d} sps={sps:7,.0f} "
                f"ret={recent_ret:7.1f} len={recent_len:5.1f} spd={spd:4.2f} vErr={v_err:4.2f} "
                f"rz={rz:4.2f} stX={st_x:4.2f} stZmax={st_z:4.2f} rAMP={r_amp_mean:4.2f} ampAcc={amp_acc:4.2f}",
                flush=True,
            )

            score = recent_ret if dc > 0 else float(rew_buf.mean().item()) * 100.0
            payload = {
                "version": "cybr_cc0_zero_root_v2_omni_terrain_weapon",
                "license": "CC0 1.0 Universal (Riglet et al. 2024 + Lencioni et al. 2019 Clinical Stairs + Quaternius/KinemIQ)",
                "obs_dim": CC0_OBS_DIM,
                "act_dim": ACT_DIM,
                "global_step": global_step,
                "model": model.state_dict(),
                "obs_rms": obs_norm.state_dict(),
                "amp_disc": amp_disc.state_dict(),
                "amp_norm": amp_disc.norm.state_dict(),
                "recent_ret": recent_ret,
                "recent_len": recent_len,
            }
            os.makedirs(os.path.dirname(os.path.abspath(out_pt)), exist_ok=True)
            torch.save(payload, out_pt.replace(".pt", "_last.pt"))
            export_zero_root_policy_npz(model, obs_norm, out_npz.replace(".npz", "_last.npz"), global_step, recent_ret, recent_len)
            if update >= 20 and score > best_score:
                best_score = score
                torch.save(payload, out_pt)
                export_zero_root_policy_npz(model, obs_norm, out_npz, global_step, recent_ret, recent_len)

    # Always ensure final NPZ exists even on short runs
    if not os.path.exists(out_npz):
        export_zero_root_policy_npz(model, obs_norm, out_npz, global_step, recent_ret, recent_len)
    print(
        f"=== Finished Strict CC0 Zero-Root-Force Training in {time.perf_counter()-t_wall0:.1f}s "
        f"| best_ret={best_score:.1f} | NPZ={out_npz} ({os.path.getsize(out_npz):,} bytes) ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=24_000_000)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--amp-weight", type=float, default=0.85)
    p.add_argument("--out-pt", type=str, default=DEFAULT_PT_OUT)
    p.add_argument("--out-npz", type=str, default=DEFAULT_NPZ_OUT)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-std-bump", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()
    train_cc0_zero_root(
        total_steps=args.steps,
        n_envs=args.envs,
        lr=args.lr,
        amp_weight=args.amp_weight,
        out_pt=args.out_pt,
        out_npz=args.out_npz,
        resume=args.resume,
        no_std_bump=args.no_std_bump,
        no_warmup=args.no_warmup,
    )
