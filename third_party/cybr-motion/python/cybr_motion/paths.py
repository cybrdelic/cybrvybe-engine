"""Self-contained asset path resolution for `cybr-motion` (100% commercial-legal, wheel-safe)."""

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, "..", ".."))


def _resolve_assets_dir() -> str:
    env_dir = os.environ.get("CYBR_MOTION_ASSETS_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)
    # Check packaged wheel location first, then editable/source checkout root
    for cand in (
        os.path.join(PACKAGE_DIR, "assets"),
        os.path.join(MODULE_ROOT, "assets"),
        os.path.join(os.getcwd(), "assets"),
    ):
        if os.path.isfile(os.path.join(cand, "humanoid_anatomy.xml")):
            return os.path.abspath(cand)
    return os.path.join(MODULE_ROOT, "assets")


ASSETS_DIR = _resolve_assets_dir()

HUMANOID_XML = os.path.join(ASSETS_DIR, "humanoid_anatomy.xml")
COMMERCIAL_BLEND_NPZ = os.path.join(ASSETS_DIR, "commercial_blendspace.npz")
MUSCLE_DECODER_NPZ = os.path.join(ASSETS_DIR, "muscle_decoder.npz")
MUSCLE_DECODER_CKPT = os.path.join(ASSETS_DIR, "muscle_decoder.pt")
MUSCLE_ENVELOPES_JSON = os.path.join(ASSETS_DIR, "muscle_envelopes.json")
ANATOMY_MANIFEST_JSON = os.path.join(ASSETS_DIR, "anatomy_manifest.json")
