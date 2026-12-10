"""
Parkour & Locomotion Arena Courses + Dynamic Obstacle XML Injector & Fast Local Lidar Sensor.

Supports:
- gauntlet_pro: Full AAA Parkour Course (Sprint -> Hurdle -> Vault Barrier -> Step-Up Platform -> Gap Leap -> Low Beam -> Drop Landing -> Balance Beam)
- sprint_track: 60m Biomechanical Sprint & Gait Calibration Track
- vault_hurdles: Sequential Hurdles (0.6m - 0.85m) & Vault Barriers (0.95m)
- platform_climb: Multi-tier Step-up & Mantel Platforms (0.45m -> 0.85m -> 1.25m)
- gap_leap: Rooftop-style Chasm Gaps (1.2m, 1.6m, 2.0m)
- drop_impact_lab: Elevated 1.8m & 2.4m Drop Towers to test eccentric landing absorption vs bone tolerances
"""

from dataclasses import dataclass, asdict
import os
import xml.etree.ElementTree as ET
import numpy as np


@dataclass
class Obstacle:
    id: str
    kind: str  # hurdle | vault_wall | platform | low_beam | balance_beam | ramp | sphere_prop | crate
    pos: list  # [x, y, z] center in MuJoCo world
    size: list  # [hx, hy, hz] half-extents
    material: str  # concrete | rubber | metal | wood | hazard
    label: str = ""
    euler: list | None = None  # optional [rx, ry, rz] radians for ramps / slopes
    dynamic_mass: float = 0.0  # > 0 spawns a free-moving dynamic physics prop (crate/block)


COURSES = {
    "gauntlet_pro": {
        "name": "Apex Parkour Gauntlet",
        "description": "Full multi-skill parkour circuit: sprint runway, hurdle, vault wall, climb deck, chasm leap, crouch beam & drop landing.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            Obstacle("h1", "hurdle", [4.2, 0.0, 0.34], [0.08, 1.1, 0.34], "hazard", "Hurdle 0.68m"),
            Obstacle("v1", "vault_wall", [8.0, 0.0, 0.46], [0.22, 1.25, 0.46], "concrete", "Vault Barrier 0.92m"),
            Obstacle("p1", "platform", [11.6, 0.0, 0.22], [0.95, 1.3, 0.22], "rubber", "Step Deck 0.44m"),
            Obstacle("p2", "platform", [14.0, 0.0, 0.44], [1.10, 1.3, 0.44], "concrete", "Climb Deck 0.88m"),
            Obstacle("p3", "platform", [18.0, 0.0, 0.44], [1.45, 1.3, 0.44], "concrete", "Gap Landing Deck (1.45m Gap)"),
            Obstacle("b1", "low_beam", [22.2, 0.0, 1.38], [0.22, 1.4, 0.20], "hazard", "Low Clearance Beam"),
            Obstacle("b1_post_l", "platform", [22.2, 1.48, 0.85], [0.12, 0.12, 0.85], "metal", "Beam Support L"),
            Obstacle("b1_post_r", "platform", [22.2, -1.48, 0.85], [0.12, 0.12, 0.85], "metal", "Beam Support R"),
            Obstacle("bal1", "balance_beam", [26.8, 0.0, 0.25], [2.4, 0.14, 0.25], "wood", "Precision Balance Rail"),
            Obstacle("drop1", "platform", [32.0, 0.0, 0.85], [1.5, 1.4, 0.85], "concrete", "Drop Tower 1.7m"),
            Obstacle("pad1", "platform", [34.8, 0.0, 0.06], [1.8, 1.6, 0.06], "rubber", "Shock Absorption Pad"),
        ],
    },
    "sprint_track": {
        "name": "Sprint & Gait Biomech Track",
        "description": "Unobstructed 60m athletic track for high-speed gait, stride cadence, and metabolic efficiency testing.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            Obstacle("lane_l", "platform", [15.0, 1.55, 0.05], [22.0, 0.08, 0.05], "metal", "Track Rail L"),
            Obstacle("lane_r", "platform", [15.0, -1.55, 0.05], [22.0, 0.08, 0.05], "metal", "Track Rail R"),
        ],
    },
    "flat": {
        "name": "Open 360° Flat Arena",
        "description": "Obstacle-free open floor for 360-degree omnidirectional steering, turning, and breakfall recovery.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [],
    },
    "vault_hurdles": {
        "name": "Hurdle & Vault Matrix",
        "description": "Progressive 0.55m-0.95m hurdles and vault barriers testing knee/hip clearance and hand-plant vaults.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            Obstacle("vh1", "hurdle", [3.5, 0.0, 0.28], [0.07, 1.2, 0.28], "hazard", "Hurdle 0.56m"),
            Obstacle("vh2", "hurdle", [7.0, 0.0, 0.36], [0.07, 1.2, 0.36], "hazard", "Hurdle 0.72m"),
            Obstacle("vv1", "vault_wall", [11.0, 0.0, 0.45], [0.22, 1.3, 0.45], "concrete", "Vault Box 0.90m"),
            Obstacle("vv2", "vault_wall", [15.5, 0.0, 0.50], [0.24, 1.3, 0.50], "wood", "High Vault 1.00m"),
            Obstacle("vh3", "hurdle", [20.0, 0.0, 0.40], [0.08, 1.2, 0.40], "hazard", "Hurdle 0.80m"),
        ],
    },
    "platform_climb": {
        "name": "Tiered Ascent & Descent",
        "description": "Stepped concrete and timber blocks ascending from 0.40m to 1.20m and dropping back to landing pads.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            Obstacle("pc1", "platform", [3.6, 0.0, 0.20], [1.0, 1.4, 0.20], "concrete", "Tier 1 (0.40m)"),
            Obstacle("pc2", "platform", [6.0, 0.0, 0.40], [1.0, 1.4, 0.40], "concrete", "Tier 2 (0.80m)"),
            Obstacle("pc3", "platform", [8.5, 0.0, 0.60], [1.1, 1.4, 0.60], "wood", "Tier 3 (1.20m)"),
            Obstacle("pc4", "platform", [11.4, 0.0, 0.35], [1.0, 1.4, 0.35], "concrete", "Step Down (0.70m)"),
            Obstacle("pc_pad", "platform", [14.5, 0.0, 0.06], [1.8, 1.6, 0.06], "rubber", "Landing Mat"),
        ],
    },
    "gap_leap": {
        "name": "Rooftop Gap Leaps",
        "description": "Elevated decks separated by 1.2m, 1.6m, and 2.0m chasms requiring full triple-extension takeoff.",
        "spawn": [0.0, 0.0, 0.80],
        "obstacles": [
            Obstacle("g_start", "platform", [1.5, 0.0, 0.40], [3.0, 1.5, 0.40], "concrete", "Takeoff Deck 1"),
            Obstacle("g_deck2", "platform", [7.7, 0.0, 0.40], [2.0, 1.5, 0.40], "concrete", "Landing Deck 2 (1.2m Gap)"),
            Obstacle("g_deck3", "platform", [13.5, 0.0, 0.45], [2.2, 1.5, 0.45], "concrete", "Landing Deck 3 (1.6m Gap)"),
            Obstacle("g_deck4", "platform", [20.2, 0.0, 0.40], [2.5, 1.5, 0.40], "rubber", "Landing Deck 4 (2.0m Gap)"),
        ],
    },
    "drop_impact_lab": {
        "name": "Bone Tolerance Drop Impact Lab",
        "description": "High-drop test rig (1.4m & 2.2m platforms) measuring tibia/femur/lumbar axial shock vs soft knee-bend absorption.",
        "spawn": [0.0, 0.0, 1.60],
        "obstacles": [
            Obstacle("tower_top", "platform", [0.0, 0.0, 0.80], [1.6, 1.6, 0.80], "metal", "Drop Platform 1.6m"),
            Obstacle("pad_land", "platform", [3.2, 0.0, 0.04], [2.2, 1.8, 0.04], "rubber", "Impact Force Plate"),
            Obstacle("tower_2", "platform", [7.5, 0.0, 1.10], [1.6, 1.6, 1.10], "concrete", "Extreme Drop 2.2m"),
        ],
    },
    "stairs_descent": {
        "name": "Grand Staircase Descent",
        "description": "8-step anatomical staircase descending from 1.44m deck (0.44m treads x 0.18m risers) to shock-absorbing runway.",
        "spawn": [0.0, 0.0, 0.91],
        "obstacles": [
            Obstacle("st0_top", "platform", [-0.4, 0.0, 0.455], [1.4, 1.5, 0.455], "concrete", "Upper Deck (0.91m)"),
            Obstacle("st1", "platform", [1.28, 0.0, 0.39], [0.28, 1.5, 0.39], "wood", "Step 1 (0.78m)"),
            Obstacle("st2", "platform", [1.84, 0.0, 0.325], [0.28, 1.5, 0.325], "concrete", "Step 2 (0.65m)"),
            Obstacle("st3", "platform", [2.40, 0.0, 0.26], [0.28, 1.5, 0.26], "wood", "Step 3 (0.52m)"),
            Obstacle("st4", "platform", [2.96, 0.0, 0.195], [0.28, 1.5, 0.195], "concrete", "Step 4 (0.39m)"),
            Obstacle("st5", "platform", [3.52, 0.0, 0.13], [0.28, 1.5, 0.13], "wood", "Step 5 (0.26m)"),
            Obstacle("st6", "platform", [4.08, 0.0, 0.065], [0.28, 1.5, 0.065], "concrete", "Step 6 (0.13m)"),
            Obstacle("st_mat", "platform", [6.06, 0.0, 0.03], [1.7, 1.6, 0.03], "rubber", "Runway Apron"),
        ],
    },
    "living_world": {
        "name": "Living-World Inertia & Obstacles",
        "description": "Dynamic physics crates, 9.5 deg ramp, 0.42m ballistic drop ledge, 16cm step-up curb, and low trip barrier.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            Obstacle("crate_kick", "crate", [2.45, 0.13, 0.11], [0.11, 0.11, 0.11], "wood", "Kickable Box (1.1kg)", dynamic_mass=1.1),
            Obstacle("crate_brush", "crate", [4.15, -0.33, 0.56], [0.15, 0.15, 0.56], "hazard", "Tall Column (4.5kg)", dynamic_mass=4.5),
            Obstacle("ramp_up", "ramp", [6.660, 0.0, 0.151], [1.268, 1.35, 0.06], "concrete", "9.5 deg Ramp", euler=[0.0, -0.166, 0.0]),
            Obstacle("ramp_deck", "platform", [9.30, 0.0, 0.21], [1.40, 1.35, 0.21], "wood", "0.42m Ledge Deck"),
            Obstacle("curb_step", "platform", [14.50, 0.0, 0.08], [0.95, 1.35, 0.08], "concrete", "16cm Curb Step"),
            Obstacle("trip_bar", "crate", [17.15, 0.0, 0.062], [0.08, 0.65, 0.062], "hazard", "6.5kg Low Trip Block", dynamic_mass=6.5),
        ],
    },
    "stair_parkour_gauntlet": {
        "name": "Procedural Staircase & Multi-Height Parkour Gauntlet",
        "description": "6-step staircase ascent (+1.02m) -> upper deck -> 4-step descent -> 0.54m hurdle leap -> 0.86m parkour vault -> 1.12m ledge mantle climb-up -> 1.25m rooftop gap leap.",
        "spawn": [0.0, 0.0, 0.0],
        "obstacles": [
            # 6-step ascending concrete & timber staircase (17cm risers x 34cm treads -> z = 1.02m!)
            Obstacle("st_up1", "platform", [2.00, 0.0, 0.085], [0.17, 1.35, 0.085], "concrete", "Stair Up 1 (0.17m)"),
            Obstacle("st_up2", "platform", [2.34, 0.0, 0.170], [0.17, 1.35, 0.170], "wood",     "Stair Up 2 (0.34m)"),
            Obstacle("st_up3", "platform", [2.68, 0.0, 0.255], [0.17, 1.35, 0.255], "concrete", "Stair Up 3 (0.51m)"),
            Obstacle("st_up4", "platform", [3.02, 0.0, 0.340], [0.17, 1.35, 0.340], "wood",     "Stair Up 4 (0.68m)"),
            Obstacle("st_up5", "platform", [3.36, 0.0, 0.425], [0.17, 1.35, 0.425], "concrete", "Stair Up 5 (0.85m)"),
            Obstacle("st_up6", "platform", [3.70, 0.0, 0.510], [0.17, 1.35, 0.510], "wood",     "Stair Up 6 (1.02m)"),
            Obstacle("st_deck", "platform", [5.07, 0.0, 0.510], [1.20, 1.35, 0.510], "concrete", "Upper Stair Deck (1.02m)"),
            # 5-step descending staircase back to ground (17cm drops x 36cm treads)
            Obstacle("st_dn1", "platform", [6.45, 0.0, 0.425], [0.18, 1.35, 0.425], "wood",     "Stair Down 1 (0.85m)"),
            Obstacle("st_dn2", "platform", [6.81, 0.0, 0.340], [0.18, 1.35, 0.340], "concrete", "Stair Down 2 (0.68m)"),
            Obstacle("st_dn3", "platform", [7.17, 0.0, 0.255], [0.18, 1.35, 0.255], "wood",     "Stair Down 3 (0.51m)"),
            Obstacle("st_dn4", "platform", [7.53, 0.0, 0.170], [0.18, 1.35, 0.170], "concrete", "Stair Down 4 (0.34m)"),
            Obstacle("st_dn5", "platform", [7.89, 0.0, 0.085], [0.18, 1.35, 0.085], "wood",     "Stair Down 5 (0.17m)"),
            # Multi-height parkour: 0.54m hurdle -> 0.86m vault barrier -> 1.12m ledge mantle deck -> 1.25m gap leap!
            Obstacle("pk_hurdle", "hurdle",     [11.40, 0.0, 0.27], [0.07, 1.25, 0.27], "hazard",   "Hurdle 0.54m"),
            Obstacle("pk_vault",  "vault_wall", [15.10, 0.0, 0.43], [0.18, 1.30, 0.43], "wood",     "Vault Barrier 0.86m"),
            Obstacle("pk_mantle", "platform",   [21.00, 0.0, 0.56], [1.90, 1.40, 0.56], "concrete", "1.12m Ledge Mantle Deck"),
            Obstacle("pk_gap_land", "platform", [26.25, 0.0, 0.56], [2.10, 1.40, 0.56], "metal",    "Gap Landing Deck (1.25m Chasm)"),
        ],
    },
}


def build_course_xml(
    base_xml_path: str,
    course_id: str,
    custom_obstacles: list | None = None,
    out_xml_path: str | None = None,
    strip_visual_meshes: bool = False,
) -> tuple[str, list[Obstacle]]:
    """Inject course obstacles into the base anatomical MuJoCo XML and return (xml_text_or_path, obstacles)."""
    course = COURSES.get(course_id, COURSES["gauntlet_pro"])
    obs_list = list(course["obstacles"])
    if custom_obstacles:
        for co in custom_obstacles:
            obs_list.append(
                Obstacle(
                    id=co["id"],
                    kind=co.get("kind", "platform"),
                    pos=co["pos"],
                    size=co["size"],
                    material=co.get("material", "concrete"),
                    label=co.get("label", co["id"]),
                    euler=co.get("euler"),
                    dynamic_mass=float(co.get("dynamic_mass", 0.0)),
                )
            )

    tree = ET.parse(base_xml_path)
    root = tree.getroot()
    # Set absolute meshdir so compiled XML loads meshes regardless of temp path
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", os.path.join(os.path.dirname(base_xml_path), "meshes"))

    if strip_visual_meshes:
        asset = root.find("asset")
        if asset is not None:
            for m_el in list(asset.findall("mesh")):
                asset.remove(m_el)
        for g_el in list(root.iter("geom")):
            if g_el.get("name", "").startswith("vis_"):
                g_el.set("type", "sphere")
                g_el.set("size", "0.005")
                if "mesh" in g_el.attrib:
                    del g_el.attrib["mesh"]

    wb = root.find("worldbody")
    # Remove any old course obstacles
    for old in list(wb.findall("geom")):
        if old.get("name", "").startswith("obs_"):
            wb.remove(old)
    for old_b in list(wb.findall("body")):
        if old_b.get("name", "").startswith("dyn_obs_"):
            wb.remove(old_b)

    mat_rgba = {
        "concrete": "0.42 0.45 0.48 1",
        "rubber": "0.14 0.16 0.19 1",
        "metal": "0.52 0.56 0.62 1",
        "wood": "0.58 0.42 0.26 1",
        "hazard": "0.95 0.55 0.08 1",
    }

    for ob in obs_list:
        if ob.dynamic_mass and ob.dynamic_mass > 0.0:
            hx, hy, hz = float(ob.size[0]), float(ob.size[1]), float(ob.size[2])
            m = float(ob.dynamic_mass)
            ix = m * (4.0 * hy * hy + 4.0 * hz * hz) / 12.0
            iy = m * (4.0 * hx * hx + 4.0 * hz * hz) / 12.0
            iz = m * (4.0 * hx * hx + 4.0 * hy * hy) / 12.0
            b_el = ET.SubElement(
                wb,
                "body",
                name=f"dyn_obs_{ob.id}",
                pos=f"{ob.pos[0]} {ob.pos[1]} {ob.pos[2]}",
            )
            ET.SubElement(b_el, "inertial", pos="0 0 0", mass=f"{m:.4f}", diaginertia=f"{ix:.5f} {iy:.5f} {iz:.5f}")
            ET.SubElement(b_el, "freejoint", name=f"fj_obs_{ob.id}")
            g_attr = {
                "name": f"obs_{ob.id}",
                "type": "box",
                "size": f"{hx} {hy} {hz}",
                "group": "5",
                "contype": "3",
                "conaffinity": "3",
                "friction": "0.32 0.015 0.002",
                "rgba": mat_rgba.get(ob.material, "0.7 0.5 0.2 1"),
            }
            if ob.euler is not None:
                g_attr["euler"] = f"{ob.euler[0]} {ob.euler[1]} {ob.euler[2]}"
            ET.SubElement(b_el, "geom", **g_attr)
        else:
            g_attr = {
                "name": f"obs_{ob.id}",
                "type": "box",
                "pos": f"{ob.pos[0]} {ob.pos[1]} {ob.pos[2]}",
                "size": f"{ob.size[0]} {ob.size[1]} {ob.size[2]}",
                "contype": "2",
                "conaffinity": "1",
                "friction": "1.1 0.03 0.002",
                "rgba": mat_rgba.get(ob.material, "0.5 0.5 0.5 1"),
            }
            if ob.euler is not None:
                g_attr["euler"] = f"{ob.euler[0]} {ob.euler[1]} {ob.euler[2]}"
            ET.SubElement(wb, "geom", **g_attr)

    xml_str = ET.tostring(root, encoding="unicode")
    if out_xml_path:
        with open(out_xml_path, "w", encoding="utf-8") as f:
            f.write(xml_str)
    return xml_str, obs_list


def sample_obstacle_lidar(pos_xy: np.ndarray, heading_yaw: float, obstacles: list[Obstacle]) -> np.ndarray:
    """
    Compute a fast 16-point forward terrain/clearance profile in the humanoid's heading frame.
    Returns shape (32,): 16 surface height samples (z_top) + 16 overhead clearance samples (z_ceil_gap).
    Sample distances along forward axis: [-0.2, 0.1, 0.35, 0.6, 0.85, 1.1, 1.4, 1.7, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.5, 5.0]
    """
    dists = np.array([-0.2, 0.1, 0.35, 0.6, 0.85, 1.1, 1.4, 1.7, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.5, 5.0], dtype=np.float32)
    c, s = float(np.cos(heading_yaw)), float(np.sin(heading_yaw))
    sx = pos_xy[0] + dists * c
    sy = pos_xy[1] + dists * s

    ground_z = np.zeros(16, dtype=np.float32)
    ceil_z = np.full(16, 3.0, dtype=np.float32)

    for ob in obstacles:
        ox, oy, oz = ob.pos
        hx, hy, hz = ob.size
        in_x = np.abs(sx - ox) <= (hx + 0.18)
        in_y = np.abs(sy - oy) <= (hy + 0.18)
        hit = in_x & in_y
        if not np.any(hit):
            continue
        z_bot = oz - hz
        z_top = oz + hz
        if z_bot > 0.65:
            # Overhead obstacle (like low_beam)
            ceil_z[hit] = np.minimum(ceil_z[hit], z_bot)
        else:
            ground_z[hit] = np.maximum(ground_z[hit], z_top)

    return np.concatenate([ground_z, ceil_z], axis=0)


def serialize_course(course_id: str, obstacles: list[Obstacle]) -> dict:
    c = COURSES.get(course_id, COURSES["gauntlet_pro"])
    return {
        "id": course_id,
        "name": c["name"],
        "description": c["description"],
        "spawn": c["spawn"],
        "obstacles": [asdict(o) for o in obstacles],
    }
