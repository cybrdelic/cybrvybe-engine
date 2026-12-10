"""
CYBR MOTION — Engine-Agnostic 76-Muscle Full-Gravity Active Ragdoll IPC Worker (Win32 Shared Memory).

Can be launched either as a module (`python -m cybr_motion.worker --shm ...`) or directly as a script.
Communicates via an exact 852-byte packed binary shared-memory struct (`RagdollShmPacket`, < 0.02 ms
IPC round-trip) + Win32 auto-reset events, bound to a parent Job Object for guaranteed clean shutdown.
"""

import argparse
import ctypes
import mmap
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

# Support direct script invocation (`python path/to/worker.py`) as well as `-m cybr_motion.worker`
if __package__ in (None, ""):
    _py_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _py_root not in sys.path:
        sys.path.insert(0, _py_root)
    from cybr_motion.env import HumanoidAnatomyEnv
    from cybr_motion.controller import CommercialActiveRagdoll
else:
    from .env import HumanoidAnatomyEnv
    from .controller import CommercialActiveRagdoll

SHM_MAGIC = 0xAE74E201
N_BODIES = 19
N_WALLS = 6

# Command flags (exact mirror of `cybr_motion/types.hpp`)
CMD_FLAG_RESET = 1 << 0
CMD_FLAG_KO_HIT = 1 << 1
CMD_FLAG_ALLOW_KO = 1 << 2
CMD_FLAG_JUMP = 1 << 3
CMD_FLAG_SHUTDOWN = 1 << 4

# State flags (exact mirror of `cybr_motion/types.hpp`)
STATE_FLAG_IS_KO = 1 << 0
STATE_FLAG_IS_GETUP = 1 << 1
STATE_FLAG_GETUP_DONE = 1 << 2
STATE_FLAG_READY = 1 << 3

BODY_NAMES_19 = (
    "pelvis",
    "lumbar",
    "thorax",
    "neck",
    "head",
    "l_upper_arm",
    "l_forearm",
    "l_hand",
    "r_upper_arm",
    "r_forearm",
    "r_hand",
    "l_thigh",
    "l_shin",
    "l_foot",
    "l_toes",
    "r_thigh",
    "r_shin",
    "r_foot",
    "r_toes",
)


class RagdollShmPacket(ctypes.Structure):
    """Exact 4-byte-aligned 852-byte POD layout mirrored verbatim in C++ (`cybr_motion/types.hpp`)."""

    _pack_ = 4
    _fields_ = [
        # ---- Command (Host Engine -> CYBR Motion) ----
        ("magic", ctypes.c_uint32),
        ("cmd_seq", ctypes.c_uint32),
        ("cmd_flags", ctypes.c_uint32),
        ("v_tgt", ctypes.c_float),
        ("vy_tgt", ctypes.c_float),
        ("wz_tgt", ctypes.c_float),
        ("reset_pos_mj", ctypes.c_float * 3),
        ("reset_yaw_mj", ctypes.c_float),
        ("push_body_idx", ctypes.c_int32),
        ("push_force_mj", ctypes.c_float * 3),
        ("terrain_z_mj", ctypes.c_float * 6),
        ("floor_normal_mj", ctypes.c_float * 3),
        ("wall_count", ctypes.c_int32),
        ("wall_pos_mj", (ctypes.c_float * 3) * N_WALLS),
        ("wall_normal_mj", (ctypes.c_float * 3) * N_WALLS),
        # ---- State (CYBR Motion -> Host Engine) ----
        ("state_seq", ctypes.c_uint32),
        ("state_flags", ctypes.c_uint32),
        ("sim_time", ctypes.c_float),
        ("speed", ctypes.c_float),
        ("balance_integrity", ctypes.c_float),
        ("peak_stress", ctypes.c_float),
        ("fracture_count", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("body_xpos_mj", (ctypes.c_float * 3) * N_BODIES),
        ("body_xquat_mj", (ctypes.c_float * 4) * N_BODIES),
        ("l_foot_grf", ctypes.c_float),
        ("r_foot_grf", ctypes.c_float),
        ("brace_l", ctypes.c_float),
        ("brace_r", ctypes.c_float),
        ("phase_label", ctypes.c_char * 32),
    ]


assert ctypes.sizeof(RagdollShmPacket) == 852, f"Expected 852-byte packet, got {ctypes.sizeof(RagdollShmPacket)}"


def _quat_from_z_to_vec(v: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] rotating +Z to unit normal v."""
    vn = float(np.linalg.norm(v))
    if vn < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = v / vn
    d = float(np.clip(u[2], -1.0, 1.0))
    if d > 0.99999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if d < -0.99999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    axis = np.array([-u[1], u[0], 0.0], dtype=np.float64)
    an = float(np.linalg.norm(axis))
    if an < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis /= an
    ang = float(np.arccos(d))
    s = np.sin(0.5 * ang)
    return np.array([np.cos(0.5 * ang), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_from_x_to_vec(v: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] rotating local +X normal to horizontal wall normal v."""
    vx, vy = float(v[0]), float(v[1])
    if np.hypot(vx, vy) < 1e-5:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    yaw = float(np.arctan2(vy, vx))
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def build_motion_env() -> tuple[HumanoidAnatomyEnv, int, list[int], list[int]]:
    """Create 76-muscle HumanoidAnatomyEnv with live MuJoCo mocap floor/slope + 6 wall/column proxy bodies (single XML compile)."""
    def _inject_mocap_proxies(xml_path: str):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        wb = root.find("worldbody")

        # Push original static flat floor deep underground (-80m) so mocap `aether_floor_proxy` carries real host terrain!
        for g_el in wb.findall("geom"):
            if g_el.get("name") == "floor":
                g_el.set("pos", "0 0 -80")

        # Append mocap bodies AFTER <body name="pelvis"> so all character body/joint/geom IDs remain untouched!
        # Multi-surface pads:
        #   - `aether_floor_proxy` supports pelvis/torso/KO body at min(z_p, z_l, z_r)
        #   - `aether_lfoot_pad` & `aether_rfoot_pad` support left & right feet at INDEPENDENT stair/curb heights!
        fl_body = ET.SubElement(wb, "body", name="aether_floor_body", mocap="true", pos="0 0 0")
        ET.SubElement(
            fl_body,
            "geom",
            name="aether_floor_proxy",
            type="box",
            pos="0 0 -0.10",
            size="4.0 4.0 0.10",
            group="0",
            contype="2",
            conaffinity="1",
            friction="2.10 0.08 0.005",
            condim="4",
            rgba="0.3 0.3 0.35 1",
        )
        for pad_name in ("aether_lfoot", "aether_rfoot"):
            pb = ET.SubElement(wb, "body", name=f"{pad_name}_body", mocap="true", pos="0 0 -50")
            ET.SubElement(
                pb,
                "geom",
                name=f"{pad_name}_pad",
                type="box",
                pos="0 0 -0.10",
                size="0.32 0.32 0.10",
                group="0",
                contype="2",
                conaffinity="1",
                friction="2.10 0.08 0.005",
                condim="4",
                rgba="0.2 0.6 0.4 0.5",
            )
        # Keep foot pads colliding cleanly ONLY with their own foot (zero opposite-foot step snag!)
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for b_other in ("r_foot", "r_toes", "r_shin", "r_thigh"):
            ET.SubElement(contact, "exclude", body1="aether_lfoot_body", body2=b_other)
        for b_other in ("l_foot", "l_toes", "l_shin", "l_thigh"):
            ET.SubElement(contact, "exclude", body1="aether_rfoot_body", body2=b_other)
        for wi in range(N_WALLS):
            w_body = ET.SubElement(wb, "body", name=f"aether_wall_body_{wi}", mocap="true", pos="0 0 -50")
            ET.SubElement(
                w_body,
                "geom",
                name=f"aether_wall_{wi}",
                type="box",
                pos="-0.06 0 0",
                size="0.06 0.55 1.35",
                group="1",
                contype="2",
                conaffinity="1",
                friction="0.85 0.02 0.002",
                rgba="0.8 0.4 0.2 1",
            )

        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(ET.tostring(root, encoding="unicode"))

    env = HumanoidAnatomyEnv(
        course_id="flat",
        strip_visual_meshes=True,
        control_mode="gpu_specialist",
        allow_getup=True,
        rsi_prob=0.0,
        fracture_enabled=True,
        xml_transform=_inject_mocap_proxies,
    )
    env.reset(seed=0)

    fl_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "aether_floor_body")
    floor_mid = int(env.model.body_mocapid[fl_bid])
    lf_pad_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "aether_lfoot_body")
    rf_pad_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "aether_rfoot_body")
    env._lfoot_pad_mid = int(env.model.body_mocapid[lf_pad_bid]) if lf_pad_bid >= 0 else -1
    env._rfoot_pad_mid = int(env.model.body_mocapid[rf_pad_bid]) if rf_pad_bid >= 0 else -1
    wall_mids = [
        int(env.model.body_mocapid[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"aether_wall_body_{wi}")])
        for wi in range(N_WALLS)
    ]
    body_ids_19 = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in BODY_NAMES_19]
    return env, floor_mid, wall_mids, body_ids_19


def sync_world_proxies(
    env: HumanoidAnatomyEnv,
    floor_mid: int,
    wall_mids: list[int],
    shm: RagdollShmPacket,
    allow_close_walls: bool = True,
) -> np.ndarray | None:
    """Update MuJoCo mocap floor/slope, independent L/R stair foot pads & wall/column boxes from host raycasts."""
    px = float(env.data.qpos[0])
    py = float(env.data.qpos[1])
    tz = np.array([shm.terrain_z_mj[i] for i in range(6)], dtype=np.float64)
    z_floor = float(tz[0]) if np.isfinite(tz[0]) else 0.0
    z_l = float(tz[1]) if np.isfinite(tz[1]) else z_floor
    z_r = float(tz[2]) if np.isfinite(tz[2]) else z_floor

    ext_tz = tz if bool(np.all(np.isfinite(tz))) else None
    fn = np.array([shm.floor_normal_mj[0], shm.floor_normal_mj[1], shm.floor_normal_mj[2]], dtype=np.float64)
    if not np.all(np.isfinite(fn)) or float(np.linalg.norm(fn)) < 0.2 or fn[2] < 0.5:
        fn = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fn /= np.linalg.norm(fn)
    if fn[2] < 0.85:
        fn = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # On multi-height terrain (stairs/curbs where |z_l - z_r| > 2cm), lower main floor pad to min(z_p, z_l, z_r)
    # and position independent per-foot pads directly beneath left & right feet!
    multi_step = abs(z_l - z_r) > 0.025 or abs(z_l - z_floor) > 0.025 or abs(z_r - z_floor) > 0.025
    z_main = min(z_floor, z_l, z_r) if multi_step else z_floor
    env.data.mocap_pos[floor_mid] = np.array([px, py, z_main], dtype=np.float64)
    env.data.mocap_quat[floor_mid] = _quat_from_z_to_vec(fn)

    lf_mid = getattr(env, "_lfoot_pad_mid", -1)
    rf_mid = getattr(env, "_rfoot_pad_mid", -1)
    if lf_mid >= 0 and rf_mid >= 0:
        if multi_step and allow_close_walls:
            lf_xy = env.data.xpos[env.l_foot_id]
            rf_xy = env.data.xpos[env.r_foot_id]
            # One-way sole guard: never teleport a solid stair pad straight upward through a planted foot!
            l_sole = float(lf_xy[2]) - 0.042
            r_sole = float(rf_xy[2]) - 0.042
            z_l_pad = min(z_l, l_sole - 0.002) if l_sole < (z_l - 0.025) else z_l
            z_r_pad = min(z_r, r_sole - 0.002) if r_sole < (z_r - 0.025) else z_r
            env.data.mocap_pos[lf_mid] = np.array([float(lf_xy[0]), float(lf_xy[1]), z_l_pad], dtype=np.float64)
            env.data.mocap_pos[rf_mid] = np.array([float(rf_xy[0]), float(rf_xy[1]), z_r_pad], dtype=np.float64)
        else:
            env.data.mocap_pos[lf_mid] = np.array([0.0, 0.0, -50.0], dtype=np.float64)
            env.data.mocap_pos[rf_mid] = np.array([0.0, 0.0, -50.0], dtype=np.float64)
        env.data.mocap_quat[lf_mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        env.data.mocap_quat[rf_mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    min_wall_dist = 0.22 if allow_close_walls else 0.65
    wc = int(np.clip(shm.wall_count, 0, N_WALLS))
    for wi in range(N_WALLS):
        mid = wall_mids[wi]
        if wi < wc:
            wp = np.array([shm.wall_pos_mj[wi][0], shm.wall_pos_mj[wi][1], shm.wall_pos_mj[wi][2]], dtype=np.float64)
            wn = np.array([shm.wall_normal_mj[wi][0], shm.wall_normal_mj[wi][1], shm.wall_normal_mj[wi][2]], dtype=np.float64)
            if (
                np.all(np.isfinite(wp))
                and np.all(np.isfinite(wn))
                and np.hypot(wn[0], wn[1]) > 0.1
                and np.hypot(wp[0] - px, wp[1] - py) >= min_wall_dist
            ):
                hn = np.array([wn[0], wn[1], 0.0], dtype=np.float64)
                hn /= np.linalg.norm(hn)
                env.data.mocap_pos[mid] = np.array([wp[0], wp[1], z_floor + 1.35], dtype=np.float64)
                env.data.mocap_quat[mid] = _quat_from_x_to_vec(hn)
                continue
        env.data.mocap_pos[mid] = np.array([0.0, 0.0, -50.0], dtype=np.float64)
        env.data.mocap_quat[mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    return ext_tz


def write_state(
    shm: RagdollShmPacket,
    env: HumanoidAnatomyEnv,
    ar: CommercialActiveRagdoll,
    body_ids_19: list[int],
    tel: dict,
    seq: int,
):
    for i, bid in enumerate(body_ids_19):
        p = env.data.xpos[bid]
        q = env.data.xquat[bid]
        shm.body_xpos_mj[i][0] = float(p[0])
        shm.body_xpos_mj[i][1] = float(p[1])
        shm.body_xpos_mj[i][2] = float(p[2])
        shm.body_xquat_mj[i][0] = float(q[0])
        shm.body_xquat_mj[i][1] = float(q[1])
        shm.body_xquat_mj[i][2] = float(q[2])
        shm.body_xquat_mj[i][3] = float(q[3])

    shm.sim_time = float(ar.sim_time)
    shm.speed = float(tel.get("spd", 0.0))
    shm.balance_integrity = float(tel.get("bal", 1.0))
    shm.peak_stress = float(tel.get("pk_stress", 0.0))
    shm.fracture_count = int(tel.get("frac", 0))
    shm.l_foot_grf = float(np.sum(env.data.sensordata[0:3]))
    shm.r_foot_grf = float(np.sum(env.data.sensordata[4:7]))
    shm.brace_l = float(ar._brace_l_smooth)
    shm.brace_r = float(ar._brace_r_smooth)

    lbl_bytes = str(tel.get("label", "IDLE")).encode("ascii", errors="ignore")[:31]
    shm.phase_label = lbl_bytes

    sflags = STATE_FLAG_READY
    if ar.ko_ragdoll:
        sflags |= STATE_FLAG_IS_KO
    if env._getup_active:
        sflags |= STATE_FLAG_IS_GETUP
    if ar.getup_completed:
        sflags |= STATE_FLAG_GETUP_DONE
    shm.state_flags = sflags
    shm.state_seq = seq


def reset_character(
    env: HumanoidAnatomyEnv,
    ar: CommercialActiveRagdoll,
    floor_mid: int,
    wall_mids: list[int],
    shm: RagdollShmPacket,
):
    env.tolerance.reset()
    env._getup_active = False
    env._getup_state = 0
    env._down_steps = 0
    rx, ry, rz_g = float(shm.reset_pos_mj[0]), float(shm.reset_pos_mj[1]), float(shm.reset_pos_mj[2])
    ryaw = float(shm.reset_yaw_mj)
    ar.reset_state(yaw=ryaw, init_pose=True)
    s0 = ar.blend.sample_full(0.0, ar.phase)
    env.data.qpos[0] = rx
    env.data.qpos[1] = ry
    env.data.qpos[2] = rz_g + float(s0["rz"])
    cy, sy = np.cos(0.5 * ryaw), np.sin(0.5 * ryaw)
    cp, sp = np.cos(0.5 * float(s0["pitch"])), np.sin(0.5 * float(s0["pitch"]))
    env.data.qpos[3] = cy * cp
    env.data.qpos[4] = -sy * sp
    env.data.qpos[5] = cy * sp
    env.data.qpos[6] = sy * cp
    env.data.qvel[: env.model.nv] = 0.0
    env.data.mocap_pos[floor_mid] = np.array([rx, ry, rz_g], dtype=np.float64)
    env.data.mocap_quat[floor_mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for mid in wall_mids:
        env.data.mocap_pos[mid] = np.array([0.0, 0.0, -50.0], dtype=np.float64)
        env.data.mocap_quat[mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ar.z_ground_smooth = rz_g
    ar.rz_prev = float(env.data.qpos[2])
    mujoco.mj_forward(env.model, env.data)


def main():
    ap = argparse.ArgumentParser(description="CYBR MOTION 76-Muscle Full-Gravity Active Ragdoll IPC Worker")
    ap.add_argument("--shm", required=True, help="Win32 shared memory mapping name")
    ap.add_argument("--cmd-event", required=True, help="Win32 command event name")
    ap.add_argument("--ack-event", required=True, help="Win32 ack event name")
    args = ap.parse_args()

    k32 = ctypes.windll.kernel32
    EVENT_ALL_ACCESS = 0x001F0003
    WAIT_OBJECT_0 = 0x00000000

    cmd_ev = k32.OpenEventW(EVENT_ALL_ACCESS, False, args.cmd_event)
    ack_ev = k32.OpenEventW(EVENT_ALL_ACCESS, False, args.ack_event)
    if not cmd_ev or not ack_ev:
        raise RuntimeError(f"Failed to open Win32 events: {args.cmd_event}, {args.ack_event}")

    shm_size = ctypes.sizeof(RagdollShmPacket)
    mm = mmap.mmap(-1, shm_size, tagname=args.shm, access=mmap.ACCESS_WRITE)
    shm = RagdollShmPacket.from_buffer(mm)

    env, floor_mid, wall_mids, body_ids_19 = build_motion_env()
    ar = CommercialActiveRagdoll(env)

    reset_character(env, ar, floor_mid, wall_mids, shm)
    write_state(shm, env, ar, body_ids_19, {"label": "BREATHING IDLE", "spd": 0.0, "bal": 1.0, "pk_stress": 0.0, "frac": 0}, 0)
    k32.SetEvent(ack_ev)

    last_seq = 0
    jump_cooldown = 0
    try:
        while True:
            rc = k32.WaitForSingleObject(cmd_ev, 500)
            if rc != WAIT_OBJECT_0:
                if shm.cmd_flags & CMD_FLAG_SHUTDOWN:
                    break
                continue
            flags = int(shm.cmd_flags)
            if flags & CMD_FLAG_SHUTDOWN:
                break
            seq = int(shm.cmd_seq)
            if seq == last_seq and not (flags & CMD_FLAG_RESET):
                k32.SetEvent(ack_ev)
                continue
            last_seq = seq

            if flags & CMD_FLAG_RESET:
                reset_character(env, ar, floor_mid, wall_mids, shm)
                write_state(shm, env, ar, body_ids_19, {"label": "BREATHING IDLE", "spd": 0.0, "bal": 1.0, "pk_stress": 0.0, "frac": 0}, seq)
                k32.SetEvent(ack_ev)
                continue

            ext_tz = sync_world_proxies(
                env,
                floor_mid,
                wall_mids,
                shm,
                allow_close_walls=(not ar.ko_ragdoll and not env._getup_active),
            )
            mujoco.mj_forward(env.model, env.data)

            if jump_cooldown > 0:
                jump_cooldown -= 1
            if (flags & CMD_FLAG_JUMP) and jump_cooldown == 0 and (not ar.ko_ragdoll) and (not env._getup_active):
                grf_tot = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
                if grf_tot > 120.0:
                    env.data.qvel[2] = max(float(env.data.qvel[2]), 3.35)
                    ar.air_drop_steps = 4
                    jump_cooldown = 30

            p_idx = int(shm.push_body_idx)
            push_body = body_ids_19[p_idx] if (0 <= p_idx < N_BODIES) else env.thorax_id
            push_f = np.array([shm.push_force_mj[0], shm.push_force_mj[1], shm.push_force_mj[2]], dtype=np.float64)
            is_ko_hit = bool(flags & CMD_FLAG_KO_HIT)
            allow_ko = bool(flags & CMD_FLAG_ALLOW_KO)
            v_tgt = float(np.clip(shm.v_tgt, -2.0, 4.6))
            vy_tgt = float(np.clip(shm.vy_tgt, -1.8, 1.8))
            wz_tgt = float(np.clip(shm.wz_tgt, -3.2, 3.2))

            push_lbl = "KNOCKDOWN IMPACT" if is_ko_hit else ("SHOVE STAGGER" if float(np.linalg.norm(push_f)) > 120.0 else "")
            v_mag = float(np.hypot(v_tgt, vy_tgt))
            if v_mag < 0.08:
                base_lbl = "PIVOT TURN" if abs(wz_tgt) > 0.28 else "BREATHING IDLE"
            elif abs(vy_tgt) > 0.55 * v_mag:
                base_lbl = "STRAFE LEFT" if vy_tgt > 0.0 else "STRAFE RIGHT"
            elif v_tgt < -0.10:
                base_lbl = "ATHLETIC BACKPEDAL"
            elif v_tgt < 1.75:
                base_lbl = "NATURAL WALK"
            elif v_tgt < 3.10:
                base_lbl = "ATHLETIC JOG"
            else:
                base_lbl = "FULL SPRINT"

            tel = ar.step(
                v_tgt=v_tgt,
                wz_tgt=wz_tgt,
                push_body=push_body,
                push_f=push_f,
                push_lbl=push_lbl,
                is_ko_hit=is_ko_hit,
                allow_ko=allow_ko,
                base_lbl=base_lbl,
                external_terrain_z=ext_tz,
                vy_tgt=vy_tgt,
            )
            write_state(shm, env, ar, body_ids_19, tel, seq)
            k32.SetEvent(ack_ev)
    finally:
        env.close()
        del shm
        mm.close()
        k32.CloseHandle(cmd_ev)
        k32.CloseHandle(ack_ev)


if __name__ == "__main__":
    main()
