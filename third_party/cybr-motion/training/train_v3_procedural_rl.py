"""
CYBR MOTION V3 — Pure Procedural-IK -> Zero-Root (`0.0 N / 0.0 Nm`) Athletic & Parkour GPU PPO Trainer.

Trains a single unified 186-D -> 39-D neural active-ragdoll policy on RTX 4060+ GPUs using:
  - ZERO proprietary mocap (100% first-party `procedural_ik_prior.py` analytical 2-bone-IK + SLIP dynamics!)
  - ZERO invisible pelvis god-forces (`0.0 N / 0.0 Nm` ALWAYS!)
  - Real muscle-driven jumps, real grounded floor-contact slides, banked sprints, cuts, ramps, stairs & shoves!
  - Exports pure uncompressed float32 weights (`assets/procedural_zero_root_v3.npz`, ~1.0 MB) for
    zero-PyTorch C++20 `NativeCpp` inference in `cybr-motion` & `cybrvybe-engine-motion`!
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
from cc0_gpu_env import RunningNormGPU
from v3_procedural_gpu_env import (
    ACT_DIM,
    V3_OBS_DIM,
    V3ProceduralZeroRootGPUEnv,
    get_v3_act_scale,
    get_v3_alpha_vec,
)

DEFAULT_PT_OUT = os.path.join(SCRIPT_DIR, "checkpoints", "procedural_zero_root_v3.pt")
DEFAULT_NPZ_OUT = os.path.join(ASSETS_DIR, "procedural_zero_root_v3.npz")


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class V3ActorCritic(nn.Module):
    """512->256->128 SiLU Actor-Critic (100% compatible with C++20 NativeZeroRootActor!)."""

    def __init__(self, obs_dim: int = V3_OBS_DIM, act_dim: int = ACT_DIM):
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
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.25))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        x_safe = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        mean = torch.nan_to_num(torch.tanh(self.actor_net(x_safe)), nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.exp(torch.clamp(torch.nan_to_num(self.log_std, nan=-1.3), -2.6, -0.55)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        if action is None:
            action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = torch.nan_to_num(self.critic_net(x_safe).squeeze(-1), nan=0.0, posinf=250.0, neginf=-250.0)
        return action, logp, ent, val


def export_v3_policy_npz(
    model: V3ActorCritic,
    obs_norm: RunningNormGPU,
    out_npz: str = DEFAULT_NPZ_OUT,
    global_step: int = 0,
    recent_ret: float = 0.0,
    recent_len: float = 0.0,
):
    sd = model.actor_net.state_dict()
    rms = obs_norm.state_dict()
    pack = {
        "obs_mean": np.asarray(rms["mean"], dtype=np.float32),
        "obs_var": np.asarray(rms["var"], dtype=np.float32),
        "act_scale": get_v3_act_scale().astype(np.float32),
        "alpha_vec": get_v3_alpha_vec().astype(np.float32),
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
        "meta": np.array([float(global_step), float(recent_ret), float(recent_len), float(V3_OBS_DIM), float(ACT_DIM), 3.0], dtype=np.float32),
        "source": np.array(
            "CYBR MOTION Phase 3 V3 Pure Procedural-IK -> Zero-Root (0.0 N / 0.0 Nm) Athletic & Parkour RL "
            "(100% First-Party Analytical 2-Bone-IK + SLIP Dynamics, ZERO Proprietary Mocap)"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(out_npz, **pack)
    return out_npz


def train_v3(
    total_steps: int = 36_000_000,
    n_envs: int = 2048,
    rollout_steps: int = 24,
    lr: float = 3.2e-4,
    out_pt: str = DEFAULT_PT_OUT,
    out_npz: str = DEFAULT_NPZ_OUT,
    resume: str | None = None,
):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)

    env = V3ProceduralZeroRootGPUEnv(n_envs=n_envs, device="cuda", eval_mode=False, max_steps=320)
    obs_raw = env.reset_all()

    model = V3ActorCritic(V3_OBS_DIM, ACT_DIM).to(device)
    obs_norm = RunningNormGPU(V3_OBS_DIM, device=device)

    start_step = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        obs_norm.load_state_dict(ck["obs_rms"])
        with torch.no_grad():
            model.log_std.clamp_(min=-1.65)
        start_step = int(ck.get("global_step", 0))
        print(f"Resumed V3 Procedural-IK Zero-Root RL from {resume} @ step {start_step:,}", flush=True)

    actor_params = list(model.actor_net.parameters()) + [model.log_std]
    critic_params = list(model.critic_net.parameters())
    opt_actor = torch.optim.AdamW(actor_params, lr=lr, eps=1e-5, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic_params, lr=lr * 3.0, eps=1e-5, weight_decay=1e-4)

    batch_size = n_envs * rollout_steps
    mb_size = min(8192, max(2048, batch_size // 6))
    num_updates = max(1, total_steps // batch_size)

    obs_buf = torch.zeros((rollout_steps, n_envs, V3_OBS_DIM), device=device)
    act_buf = torch.zeros((rollout_steps, n_envs, ACT_DIM), device=device)
    logp_buf = torch.zeros((rollout_steps, n_envs), device=device)
    val_buf = torch.zeros((rollout_steps, n_envs), device=device)
    rew_buf = torch.zeros((rollout_steps, n_envs), device=device)
    done_buf = torch.zeros((rollout_steps, n_envs), device=device)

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
        f"=== CYBR MOTION V3: Pure Procedural-IK -> Zero-Root (0.0 N / 0.0 Nm) Athletic & Parkour GPU PPO ===\n"
        f"  n_envs={n_envs} | obs={V3_OBS_DIM} | batch={batch_size:,} | mb={mb_size} | updates={num_updates} | target={total_steps:,}",
        flush=True,
    )

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1.0) / num_updates
        cur_lr = max(lr * frac, 3.0e-5)
        opt_actor.param_groups[0]["lr"] = cur_lr
        opt_critic.param_groups[0]["lr"] = cur_lr * 3.0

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

            nxt_raw, rew, dones = env.step(action)
            rew_buf[t] = rew
            done_buf[t] = dones.float()

            ep_ret.add_(rew)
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
            # Keep WDDM responsive alongside desktop/engine apps!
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

        b_obs = obs_buf.reshape(-1, V3_OBS_DIM)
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
                actor_loss = pg_loss - 0.0006 * ent.mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()

                if torch.isfinite(actor_loss):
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
            loco_m = env.skill_mode == 0
            v_err = float(torch.hypot(vf_m[loco_m] - env.cmd_vx[loco_m], vl_m[loco_m] - env.cmd_vy[loco_m]).mean().item()) if bool(loco_m.any()) else 0.0
            jm = env.diag_jump_peak_rz > 0.1
            j_pk = float(env.diag_jump_peak_rz[jm].mean().item()) if bool(jm.any()) else 0.0
            sm = env.diag_slide_min_rz < 0.99
            s_min = float(env.diag_slide_min_rz[sm].mean().item()) if bool(sm.any()) else 0.0
            pkm = env.env_role == 3
            pk_x = float(env.qpos[pkm, 0].mean().item()) if bool(pkm.any()) else 0.0
            print(
                f"[{update:4d}/{num_updates}] step={global_step:10,d} sps={sps:7,.0f} "
                f"ret={recent_ret:7.1f} len={recent_len:5.1f} spd={spd:4.2f} vErr={v_err:4.2f} "
                f"jmpPkRz={j_pk:4.2f} sldMinRz={s_min:4.2f} pkX={pk_x:5.2f}",
                flush=True,
            )

            score = recent_ret if dc > 0 else float(rew_buf.mean().item()) * 100.0
            payload = {
                "version": "cybr_v3_procedural_ik_zero_root_parkour",
                "obs_dim": V3_OBS_DIM,
                "act_dim": ACT_DIM,
                "global_step": global_step,
                "model": model.state_dict(),
                "obs_rms": obs_norm.state_dict(),
                "recent_ret": recent_ret,
                "recent_len": recent_len,
            }
            os.makedirs(os.path.dirname(os.path.abspath(out_pt)), exist_ok=True)
            torch.save(payload, out_pt.replace(".pt", "_last.pt"))
            export_v3_policy_npz(model, obs_norm, out_npz.replace(".npz", "_last.npz"), global_step, recent_ret, recent_len)
            if update >= 20 and score > best_score:
                best_score = score
                torch.save(payload, out_pt)
                export_v3_policy_npz(model, obs_norm, out_npz, global_step, recent_ret, recent_len)

    if not os.path.exists(out_npz):
        export_v3_policy_npz(model, obs_norm, out_npz, global_step, recent_ret, recent_len)
    print(
        f"=== Finished V3 Procedural-IK Zero-Root Training in {time.perf_counter()-t_wall0:.1f}s "
        f"| best_ret={best_score:.1f} | NPZ={out_npz} ({os.path.getsize(out_npz):,} bytes) ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=36_000_000)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3.2e-4)
    p.add_argument("--out-pt", type=str, default=DEFAULT_PT_OUT)
    p.add_argument("--out-npz", type=str, default=DEFAULT_NPZ_OUT)
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args()
    train_v3(
        total_steps=args.steps,
        n_envs=args.envs,
        lr=args.lr,
        out_pt=args.out_pt,
        out_npz=args.out_npz,
        resume=args.resume,
    )
