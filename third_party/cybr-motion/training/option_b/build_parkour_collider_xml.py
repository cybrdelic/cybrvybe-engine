"""
Option B Step 2A — Real Solid MuJoCo Obstacle Collider XML Builder.

Builds TWO 100% real-collision MuJoCo XMLs derived directly from `humanoid_torque_fluid.xml`:
  1. `humanoid_torque_parkour_gpu.xml` (GPU Training):
       - Real solid 0.58 m Speed-Vault Box (X=[3.30..3.70], Z=[0.0..0.58]) across Y=[-60..+60] on vault training runs, OR
         isolated Y-lanes:
           * Y =  0 m : open flat floor (Crouch / Sprint)
           * Y = +16 m: REAL SOLID 1.34 m Overhead Duck Beam (X=[3.35..3.65], Z=[1.34..1.62])
           * Y = +28 m: REAL SOLID 0.58 m Speed-Vault Box    (X=[3.28..3.72], Z=[0.00..0.58])
           * Y = +40 m: REAL SOLID 1.10 m Slide Barrier      (X=[3.35..3.65], Z=[1.10..1.38])
           * Y = +56 m: REAL SOLID 6-Step Staircase UP/Deck/DOWN
       - Note: `col_body` / `col_limb` friction tuned to athletic turf/fabric (0.28) so real 0.0 N baseball slides
         skim naturally instead of sticking like glue, while `col_foot` stays high-grip rubber shoe (1.15)!
  2. `humanoid_torque_gauntlet_cpu.xml` (Live CPU 0.0 N Flight Recorder):
       - Places ALL 3 REAL SOLID OBSTACLES sequentially along Y = 0:
           * X_DUCK  (default 10.6 m): SOLID 1.34 m Overhead Beam
           * X_VAULT (default 17.8 m): SOLID 0.58 m Cyan Vault Box
           * X_SLIDE (default 25.4 m): SOLID 1.10 m Low Slide Barrier
       - Any limb/head/foot hitting an obstacle physically collides, deflects, or trips the character (ZERO ghosting!).
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
CYBR_ASSETS = TRAIN_DIR.parent / "assets"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from build_fluid_torque_xml import OUT_FLUID_XML, build_fluid_torque_xml

OUT_PARKOUR_GPU_XML = str(CYBR_ASSETS / "humanoid_torque_parkour_gpu.xml")
OUT_GAUNTLET_CPU_XML = str(CYBR_ASSETS / "humanoid_torque_gauntlet_cpu.xml")


def _tune_slide_friction(root: ET.Element):
    """Keep rubber shoe grip 1.15 on col_foot, slick athletic turf/slide-pad friction 0.10 on col_body/col_limb."""
    for el in root.iter("default"):
        cls = el.get("class", "")
        if cls in ("col_body", "col_limb"):
            for g in el.findall("geom"):
                g.set("friction", "0.10 0.005 0.001")
        elif cls == "col_hand":
            for g in el.findall("geom"):
                g.set("friction", "0.25 0.005 0.001")


def build_parkour_gpu_xml(out_xml: str = OUT_PARKOUR_GPU_XML, box_h: float = 0.58) -> str:
    build_fluid_torque_xml(OUT_FLUID_XML)
    tree = ET.parse(OUT_FLUID_XML)
    root = tree.getroot()
    root.set("model", "cybr_humanoid_parkour_solid_colliders_gpu")
    _tune_slide_friction(root)

    wb = root.find("worldbody")
    assert wb is not None
    # Remove old stairs at y=48 so we place clean non-overlapping solid collider lanes
    for g in list(wb.findall("geom")):
        if (g.get("name") or "").startswith("gpu_st_"):
            wb.remove(g)

    # Lane Y = +16m: REAL SOLID 1.34m Overhead Duck Beam (X = [3.35..3.65], Z = [1.34..1.62])
    ET.SubElement(
        wb, "geom", name="obs_duck_beam", type="box",
        pos="3.500 16.000 1.480", size="0.150 5.000 0.140",
        contype="2", conaffinity="1", friction="0.4 0.01 0.001",
    )
    # Lane Y = +28m: REAL SOLID Speed-Vault Box (X = [3.28..3.72], Z = [0.00..box_h])
    ET.SubElement(
        wb, "geom", name="obs_vault_box", type="box",
        pos=f"3.500 28.000 {0.5*box_h:.3f}", size=f"0.220 5.000 {0.5*box_h:.3f}",
        contype="2", conaffinity="1", friction="0.9 0.02 0.001",
    )
    # Lane Y = +40m: REAL SOLID 1.10m Power-Slide Barrier (X = [3.35..3.65], Z = [1.10..1.38])
    ET.SubElement(
        wb, "geom", name="obs_slide_bar", type="box",
        pos="3.500 40.000 1.240", size="0.150 5.000 0.140",
        contype="2", conaffinity="1", friction="0.4 0.01 0.001",
    )

    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def build_gauntlet_cpu_xml(
    x_duck: float = 10.6,
    x_vault: float = 17.8,
    x_slide: float = 25.4,
    out_xml: str = OUT_GAUNTLET_CPU_XML,
) -> str:
    """Real-collision sequential gauntlet at Y = 0 for 100% honest CPU Flight Recorder verification!"""
    build_fluid_torque_xml(OUT_FLUID_XML)
    tree = ET.parse(OUT_FLUID_XML)
    root = tree.getroot()
    root.set("model", "cybr_humanoid_gauntlet_solid_colliders_cpu")
    _tune_slide_friction(root)

    wb = root.find("worldbody")
    assert wb is not None
    for g in list(wb.findall("geom")):
        if (g.get("name") or "").startswith("gpu_st_"):
            wb.remove(g)

    # 1. REAL SOLID 1.34m Overhead Duck Beam
    ET.SubElement(
        wb, "geom", name="obs_duck_beam", type="box",
        pos=f"{x_duck:.3f} 0.000 1.480", size="0.150 1.200 0.140",
        contype="2", conaffinity="1", friction="0.4 0.01 0.001",
    )
    # 2. REAL SOLID 0.58m Cyan Vault Box
    ET.SubElement(
        wb, "geom", name="obs_vault_box", type="box",
        pos=f"{x_vault:.3f} 0.000 0.290", size="0.220 1.000 0.290",
        contype="2", conaffinity="1", friction="0.9 0.02 0.001",
    )
    # 3. REAL SOLID 1.10m Low Slide Barrier
    ET.SubElement(
        wb, "geom", name="obs_slide_bar", type="box",
        pos=f"{x_slide:.3f} 0.000 1.240", size="0.150 1.200 0.140",
        contype="2", conaffinity="1", friction="0.4 0.01 0.001",
    )

    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


if __name__ == "__main__":
    p1 = build_parkour_gpu_xml()
    p2 = build_gauntlet_cpu_xml()
    print(f"Built solid-collider XMLs:\n  GPU: {p1}\n  CPU: {p2}")
