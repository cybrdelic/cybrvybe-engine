"""Export Intel Jungle Ruins foliage from OpenUSD into JungleRuins.gltf/.bin.

Idempotent hybrid exporter:
- Keeps static meshes (Pyramid, Terrain, Creek) and instanced foliage/tree prototypes.
- Welds unique vertices for Moss_01..03 (cached in scripts/moss_prototypes.npz) and
  bakes 20,000 height-stratified Moss instances across all pyramid tiers into 16
  spatial chunks (single-BLAS per chunk -> negligible TLAS cost).
- Exports hardware-instanced nodes for Pyramid Grass_B, foreground Meadow
  (Grass_B, Grass_A, Shrub), RiverSeedling, RiverSapling, RiverForest, QueenForest.
"""

import json
import os
import numpy as np
from pxr import Usd, UsdGeom, Gf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
ASSET_DIR = os.path.join(ROOT_DIR, "assets", "intel_jungle_ruins")
GLTF_PATH = os.path.join(ASSET_DIR, "JungleRuins.gltf")
BIN_PATH = os.path.join(ASSET_DIR, "JungleRuins.bin")
USD_PATH = os.path.join(ASSET_DIR, "USD", "JungleRuins_Karma.usda")
MOSS_CACHE_PATH = os.path.join(SCRIPT_DIR, "moss_prototypes.npz")

CAM_POS = np.array([0.0, 1.385, 0.0], dtype=np.float64)
CAM_FWD = np.array([-0.6256, 0.03, -0.7800], dtype=np.float64)
CAM_FWD /= np.linalg.norm(CAM_FWD)

AXIS_B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
USD_CAM_OFFSET = np.array([57250.0, 76650.0, 0.0], dtype=np.float64)


def read_accessor(gltf, bin_bytes, acc_idx):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    ctype_map = {
        5126: np.float32,
        5125: np.uint32,
        5123: np.uint16,
        5121: np.uint8,
    }
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt = np.dtype(ctype_map[acc["componentType"]])
    ncomp = ncomp_map[acc["type"]]
    count = acc["count"]
    elem_bytes = dt.itemsize * ncomp
    if stride and stride != elem_bytes:
        raw = np.frombuffer(bin_bytes, dtype=np.uint8, count=count * stride, offset=offset)
        raw = raw.reshape(count, stride)[:, :elem_bytes].tobytes()
        arr = np.frombuffer(raw, dtype=dt)
    else:
        arr = np.frombuffer(bin_bytes, dtype=dt, count=count * ncomp, offset=offset)
    arr = np.array(arr, copy=True)
    return arr if ncomp == 1 else arr.reshape(count, ncomp)


def extract_or_load_moss_prototypes(old_g, old_bin):
    if os.path.exists(MOSS_CACHE_PATH):
        data = np.load(MOSS_CACHE_PATH)
        protos = {}
        for name in ["Moss_01", "Moss_02", "Moss_03"]:
            protos[name] = {
                "pos": data[f"{name}_pos"],
                "norm": data[f"{name}_norm"],
                "uv": data[f"{name}_uv"],
                "idx": data[f"{name}_idx"],
                "mat": int(data[f"{name}_mat"][0]),
            }
        print("Loaded welded moss prototypes from cache:", MOSS_CACHE_PATH)
        return protos

    protos = {}
    save_dict = {}
    for m in old_g["meshes"]:
        mname = m["name"]
        if mname in ("Moss_01", "Moss_02", "Moss_03") and mname not in protos:
            p = m["primitives"][0]
            pos = read_accessor(old_g, old_bin, p["attributes"]["POSITION"]).astype(np.float32)
            norm = read_accessor(old_g, old_bin, p["attributes"]["NORMAL"]).astype(np.float32)
            uv = read_accessor(old_g, old_bin, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = read_accessor(old_g, old_bin, p["indices"]).astype(np.uint32)

            # Weld identical (pos, norm, uv) vertices
            stacked = np.hstack([pos, norm, uv])
            void_view = stacked.view(np.dtype((np.void, stacked.dtype.itemsize * stacked.shape[1]))).ravel()
            _, first_idx, inv_idx = np.unique(void_view, return_index=True, return_inverse=True)
            order = np.argsort(first_idx)
            remap = np.empty_like(order)
            remap[order] = np.arange(len(order), dtype=np.uint32)
            keep_idx = first_idx[order]

            w_pos = pos[keep_idx]
            w_norm = norm[keep_idx]
            w_uv = uv[keep_idx]
            w_idx = remap[inv_idx[idx]].astype(np.uint32)
            mat_id = int(p.get("material", 22))

            protos[mname] = {"pos": w_pos, "norm": w_norm, "uv": w_uv, "idx": w_idx, "mat": mat_id}
            save_dict[f"{mname}_pos"] = w_pos
            save_dict[f"{mname}_norm"] = w_norm
            save_dict[f"{mname}_uv"] = w_uv
            save_dict[f"{mname}_idx"] = w_idx
            save_dict[f"{mname}_mat"] = np.array([mat_id], dtype=np.int32)
            print(f"Welded {mname}: {len(pos)} -> {len(w_pos)} verts, {len(w_idx)//3} tris, mat={mat_id}")

    if len(protos) != 3:
        raise RuntimeError(f"Expected Moss_01..03 in {GLTF_PATH}, found {list(protos.keys())}")
    np.savez(MOSS_CACHE_PATH, **save_dict)
    print("Saved welded moss prototypes to:", MOSS_CACHE_PATH)
    return protos


class BinBuilder:
    def __init__(self):
        self.chunks = bytearray()
        self.buffer_views = []
        self.accessors = []

    def add_array(self, arr, comp_type, acc_type, target=None, with_minmax=False):
        arr = np.ascontiguousarray(arr)
        pad = (-len(self.chunks)) % 4
        if pad:
            self.chunks.extend(b"\x00" * pad)
        offset = len(self.chunks)
        raw = arr.tobytes()
        self.chunks.extend(raw)

        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)

        acc = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax and arr.shape[0] > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(self.accessors)
        self.accessors.append(acc)
        return acc_idx


def quats_to_rmats_col(wxyz):
    """Convert (N, 4) [w, x, y, z] quaternions to (N, 3, 3) column-vector rotation matrices.

    Matches numpy(Gf.Matrix4d(1.0).SetRotate(Gf.Quatd(w, x, y, z)))[:3, :3].T.
    """
    w = wxyz[:, 0]
    x = wxyz[:, 1]
    y = wxyz[:, 2]
    z = wxyz[:, 3]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    n = np.where(n > 1e-12, n, 1.0)
    w, x, y, z = w / n, x / n, y / n, z / n

    R = np.empty((len(w), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def verify_quaternion_math(stage):
    for p in stage.Traverse():
        if p.IsA(UsdGeom.PointInstancer):
            pi = UsdGeom.PointInstancer(p)
            oris = pi.GetOrientationsAttr().Get()
            if oris and len(oris) > 0:
                ori = oris[0]
                w = float(ori.GetReal())
                im = ori.GetImaginary()
                qd = Gf.Quatd(w, float(im[0]), float(im[1]), float(im[2])).GetNormalized()
                ref = np.array(Gf.Matrix4d(1.0).SetRotate(qd), dtype=np.float64)[:3, :3].T
                ours = quats_to_rmats_col(np.array([[w, float(im[0]), float(im[1]), float(im[2])]]))[0]
                err = float(np.max(np.abs(ref - ours)))
                print(f"Quaternion verification max abs error: {err:.2e}")
                assert err < 1e-4, f"Quaternion convention mismatch: {err}"
                return


def usd_to_yup_arrays(pos_u, ori_u, scl_u, s_mult):
    p_u = np.asarray(pos_u, dtype=np.float64)
    p_yup = np.empty_like(p_u)
    p_yup[:, 0] = (p_u[:, 0] - USD_CAM_OFFSET[0]) * 0.01
    p_yup[:, 1] = p_u[:, 2] * 0.01
    p_yup[:, 2] = -(p_u[:, 1] - USD_CAM_OFFSET[1]) * 0.01

    # Extract [w, x, y, z] fast
    if hasattr(ori_u[0], "GetReal"):
        wxyz = np.array(
            [[float(q.GetReal()), float(q.GetImaginary()[0]), float(q.GetImaginary()[1]), float(q.GetImaginary()[2])]
             for q in ori_u],
            dtype=np.float64,
        )
    else:
        wxyz = np.asarray(ori_u, dtype=np.float64)

    R_col = quats_to_rmats_col(wxyz)  # (N, 3, 3)
    # B @ R_col @ B.T
    M_rot = np.einsum("ij,njk,lk->nil", AXIS_B, R_col, AXIS_B)

    s_u = np.asarray(scl_u, dtype=np.float64)
    s_yup = np.empty_like(s_u)
    s_yup[:, 0] = s_u[:, 0] * 0.01 * s_mult[0]
    s_yup[:, 1] = s_u[:, 2] * 0.01 * s_mult[1]
    s_yup[:, 2] = s_u[:, 1] * 0.01 * s_mult[2]

    M_3x3 = M_rot * s_yup[:, None, :]
    return p_yup, M_3x3


def height_stratified_sample(indices, y_vals, target_n, rng, bins=10):
    if len(indices) <= target_n:
        return indices
    y_min = float(y_vals[indices].min())
    y_max = float(y_vals[indices].max())
    edges = np.linspace(y_min - 1e-4, y_max + 1e-4, bins + 1)
    chosen = []
    leftover = []
    per_bin = max(1, target_n // bins)
    for b in range(bins):
        mask = (y_vals[indices] >= edges[b]) & (y_vals[indices] < edges[b + 1])
        bin_idx = indices[mask]
        if len(bin_idx) == 0:
            continue
        if len(bin_idx) <= per_bin:
            chosen.append(bin_idx)
        else:
            pick = rng.choice(len(bin_idx), size=per_bin, replace=False)
            chosen.append(bin_idx[pick])
            rest_mask = np.ones(len(bin_idx), dtype=bool)
            rest_mask[pick] = False
            leftover.append(bin_idx[rest_mask])

    chosen_arr = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
    need = target_n - len(chosen_arr)
    if need > 0 and leftover:
        pool = np.concatenate(leftover)
        if len(pool) <= need:
            chosen_arr = np.concatenate([chosen_arr, pool])
        else:
            extra = pool[rng.choice(len(pool), size=need, replace=False)]
            chosen_arr = np.concatenate([chosen_arr, extra])
    elif len(chosen_arr) > target_n:
        chosen_arr = chosen_arr[rng.choice(len(chosen_arr), size=target_n, replace=False)]
    return chosen_arr


def collect_category_instances(stage, pi_list, proto_map, valid_filter_fn=None):
    all_p = []
    all_m = []
    all_mesh = []
    for p in pi_list:
        pi = UsdGeom.PointInstancer(p)
        pos_attr = pi.GetPositionsAttr().Get()
        ori_attr = pi.GetOrientationsAttr().Get()
        scl_attr = pi.GetScalesAttr().Get()
        pidx_attr = pi.GetProtoIndicesAttr().Get()
        targets = pi.GetPrototypesRel().GetTargets()
        if not pos_attr or not ori_attr or not scl_attr or not pidx_attr or not targets:
            continue

        proto_names = [str(t).split("/")[-1] for t in targets]
        # Map each proto index to destination mesh key
        local_proto_keys = []
        valid_proto = True
        for pn in proto_names:
            if pn in proto_map:
                local_proto_keys.append(proto_map[pn])
            else:
                local_proto_keys.append(None)

        pidx = np.asarray(pidx_attr, dtype=np.int32)
        pos_u = np.asarray(pos_attr, dtype=np.float64)
        # Keep only valid proto indices
        valid_mask = np.array([0 <= k < len(local_proto_keys) and local_proto_keys[k] is not None for k in pidx], dtype=bool)
        if not np.any(valid_mask):
            continue

        pos_u = pos_u[valid_mask]
        # Convert quick Y-up position first for fast spatial culling before trig
        p_yup = np.empty_like(pos_u)
        p_yup[:, 0] = (pos_u[:, 0] - USD_CAM_OFFSET[0]) * 0.01
        p_yup[:, 1] = pos_u[:, 2] * 0.01
        p_yup[:, 2] = -(pos_u[:, 1] - USD_CAM_OFFSET[1]) * 0.01

        if valid_filter_fn is not None:
            keep = valid_filter_fn(p_yup, p.GetName())
            if not np.any(keep):
                continue
        else:
            keep = np.ones(len(p_yup), dtype=bool)

        # Build index into original attributes
        orig_indices = np.flatnonzero(valid_mask)[keep]
        all_p.append((pos_attr, ori_attr, scl_attr, pidx, local_proto_keys, orig_indices, p.GetName()))

    return all_p


def realize_subset(records, selected_global_indices, s_mult):
    """Build world Y-up positions, 3x3 linear matrices, and proto keys for selected global indices."""
    # Flatten index mapping per record
    offsets = []
    cur = 0
    for rec in records:
        cnt = len(rec[5])
        offsets.append((cur, cur + cnt))
        cur += cnt

    sel_sorted = np.sort(selected_global_indices)
    out_pos = []
    out_mat = []
    out_key = []

    ptr = 0
    n_sel = len(sel_sorted)
    for rec, (s_off, e_off) in zip(records, offsets):
        if ptr >= n_sel:
            break
        lo = ptr
        while ptr < n_sel and sel_sorted[ptr] < e_off:
            ptr += 1
        if ptr == lo:
            continue

        local_pick = sel_sorted[lo:ptr] - s_off
        orig_idx = rec[5][local_pick]
        pos_attr, ori_attr, scl_attr, pidx, local_proto_keys, _, _ = rec

        pos_sub = [pos_attr[int(i)] for i in orig_idx]
        ori_sub = [ori_attr[int(i)] for i in orig_idx]
        scl_sub = [scl_attr[int(i)] for i in orig_idx]
        p_yup, M_3x3 = usd_to_yup_arrays(pos_sub, ori_sub, scl_sub, s_mult)
        keys = [local_proto_keys[int(pidx[int(i)])] for i in orig_idx]

        out_pos.append(p_yup)
        out_mat.append(M_3x3)
        out_key.extend(keys)

    if not out_pos:
        return np.empty((0, 3)), np.empty((0, 3, 3)), []
    return np.vstack(out_pos), np.vstack(out_mat), out_key


def cam_dist_cos(p_yup):
    d = p_yup - CAM_POS[None, :]
    dist = np.linalg.norm(d, axis=1)
    cos_ang = np.einsum("ij,j->i", d, CAM_FWD) / np.maximum(dist, 1e-6)
    return dist, cos_ang


def main():
    print("Loading original glTF and bin into memory...")
    with open(GLTF_PATH, "r") as f:
        old_g = json.load(f)
    with open(BIN_PATH, "rb") as f:
        old_bin = f.read()

    moss_protos = extract_or_load_moss_prototypes(old_g, old_bin)

    # Identify static & foliage prototype meshes to preserve (idempotent!)
    kept_old_meshes = []
    for m in old_g["meshes"]:
        name = m["name"]
        if name.startswith("Moss_") or name.startswith("MossChunk_"):
            continue
        kept_old_meshes.append(m)

    bb = BinBuilder()
    new_meshes = []
    proto_mesh_map = {}
    acc_remap = {}

    def copy_accessor(old_acc_idx, target, with_minmax=False):
        if old_acc_idx in acc_remap:
            return acc_remap[old_acc_idx]
        old_acc = old_g["accessors"][old_acc_idx]
        arr = read_accessor(old_g, old_bin, old_acc_idx)
        comp_type = old_acc["componentType"]
        acc_type = old_acc["type"]
        if target == 34962:
            arr = arr.astype(np.float32)
            comp_type = 5126
        elif target == 34963:
            if arr.max(initial=0) < 65536 and arr.dtype == np.uint16:
                arr = arr.astype(np.uint16)
                comp_type = 5123
            else:
                arr = arr.astype(np.uint32)
                comp_type = 5125
        new_idx = bb.add_array(arr, comp_type, acc_type, target=target, with_minmax=with_minmax)
        acc_remap[old_acc_idx] = new_idx
        return new_idx

    for m in kept_old_meshes:
        new_prims = []
        for p in m["primitives"]:
            attrs = {}
            attrs["POSITION"] = copy_accessor(p["attributes"]["POSITION"], 34962, with_minmax=True)
            if "NORMAL" in p["attributes"]:
                attrs["NORMAL"] = copy_accessor(p["attributes"]["NORMAL"], 34962)
            if "TEXCOORD_0" in p["attributes"]:
                attrs["TEXCOORD_0"] = copy_accessor(p["attributes"]["TEXCOORD_0"], 34962)
            prim_obj = {"attributes": attrs, "mode": p.get("mode", 4)}
            if "material" in p:
                prim_obj["material"] = p["material"]
            if "indices" in p:
                prim_obj["indices"] = copy_accessor(p["indices"], 34963)
            new_prims.append(prim_obj)

        mi = len(new_meshes)
        new_meshes.append({"name": m["name"], "primitives": new_prims})
        proto_mesh_map[m["name"]] = mi

    print(f"Copied {len(new_meshes)} base/prototype meshes into BinBuilder ({len(bb.chunks)/1e6:.1f} MB)")

    # Static root nodes for terrain, pyramid, creek
    static_names = {"Pyramid_v1a", "M_4x3_01", "M_4x3_02", "M_3x3_01", "M_3x3_02", "M_3x3_03", "M_4x3_03", "Creek"}
    new_nodes = []
    for sname in ["Pyramid_v1a", "M_4x3_01", "M_4x3_02", "M_3x3_01", "M_3x3_02", "M_3x3_03", "M_4x3_03", "Creek"]:
        if sname in proto_mesh_map:
            new_nodes.append({"name": sname, "mesh": proto_mesh_map[sname]})
        else:
            raise RuntimeError(f"Missing static mesh {sname}")

    print("Opening OpenUSD stage:", USD_PATH)
    stage = Usd.Stage.Open(USD_PATH)
    verify_quaternion_math(stage)

    all_pis = [p for p in stage.Traverse() if p.IsA(UsdGeom.PointInstancer)]
    print(f"Traversed {len(all_pis)} USD PointInstancers")

    rng = np.random.default_rng(42)

    # ---- A. Static-baked welded Moss (24,000 front-facing tufts -> 16 spatial chunks) ----
    moss_pis = [p for p in all_pis if p.GetName().startswith("Moss_")]
    moss_proto_map = {"Moss_01": "Moss_01", "Moss_02": "Moss_02", "Moss_03": "Moss_03"}

    def moss_filter(p_yup, _name):
        _, cos_ang = cam_dist_cos(p_yup)
        return ((p_yup[:, 0] > -30.5) | (p_yup[:, 2] > -44.5)) & (cos_ang > 0.55)

    moss_recs = collect_category_instances(stage, moss_pis, moss_proto_map, moss_filter)
    # Build combined p_yup array for stratified height selection
    moss_y = np.concatenate([
        ((np.asarray([rec[0][int(i)] for i in rec[5]], dtype=np.float64)[:, 2]) * 0.01)
        for rec in moss_recs
    ])
    total_moss_cand = len(moss_y)
    moss_pick = height_stratified_sample(np.arange(total_moss_cand, dtype=np.int64), moss_y, 24000, rng, bins=10)
    m_pos, m_mat, m_keys = realize_subset(moss_recs, moss_pick, s_mult=[2.9, 2.5, 3.2])
    print(f"Moss candidates={total_moss_cand}, sampled={len(m_pos)}, Y range=[{m_pos[:,1].min():.2f}, {m_pos[:,1].max():.2f}]")

    # Assign instances to 4x2x2 spatial grid over realized moss bounds
    pmin = m_pos.min(axis=0) - 1e-3
    pmax = m_pos.max(axis=0) + 1e-3
    gx = np.clip(((m_pos[:, 0] - pmin[0]) / (pmax[0] - pmin[0]) * 4).astype(int), 0, 3)
    gy = np.clip(((m_pos[:, 1] - pmin[1]) / (pmax[1] - pmin[1]) * 2).astype(int), 0, 1)
    gz = np.clip(((m_pos[:, 2] - pmin[2]) / (pmax[2] - pmin[2]) * 2).astype(int), 0, 1)
    chunk_ids = gx * 4 + gy * 2 + gz

    moss_chunks_added = 0
    moss_tris_total = 0
    for cid in range(16):
        c_idx = np.flatnonzero(chunk_ids == cid)
        if len(c_idx) == 0:
            continue
        pos_list, norm_list, uv_list, tri_list = [], [], [], []
        v_base = 0
        for inst_i in c_idx:
            proto = moss_protos[m_keys[inst_i]]
            M = m_mat[inst_i]
            N_mat = np.linalg.inv(M).T
            t = m_pos[inst_i]

            vp = (proto["pos"].astype(np.float64) @ M.T) + t[None, :]
            vn = proto["norm"].astype(np.float64) @ N_mat.T
            vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
            vn = np.where(vn_len > 1e-8, vn / np.maximum(vn_len, 1e-8), np.array([0.0, 1.0, 0.0]))

            pos_list.append(vp.astype(np.float32))
            norm_list.append(vn.astype(np.float32))
            uv_list.append(proto["uv"])
            tri_list.append(proto["idx"] + v_base)
            v_base += len(vp)

        c_pos = np.vstack(pos_list)
        c_norm = np.vstack(norm_list)
        c_uv = np.vstack(uv_list)
        c_tri = np.concatenate(tri_list).astype(np.uint32)

        acc_pos = bb.add_array(c_pos, 5126, "VEC3", target=34962, with_minmax=True)
        acc_nrm = bb.add_array(c_norm, 5126, "VEC3", target=34962)
        acc_uv = bb.add_array(c_uv, 5126, "VEC2", target=34962)
        acc_idx = bb.add_array(c_tri, 5125, "SCALAR", target=34963)

        mi = len(new_meshes)
        new_meshes.append({
            "name": f"MossChunk_{cid:02d}",
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                "indices": acc_idx,
                "material": 22,
                "mode": 4,
            }],
        })
        new_nodes.append({"name": f"MossChunk_{cid:02d}", "mesh": mi})
        moss_chunks_added += 1
        moss_tris_total += len(c_tri) // 3

    print(f"Baked {len(m_pos)} moss tufts into {moss_chunks_added} chunks ({moss_tris_total:,} tris)")

    # Helper to append instanced nodes
    def add_instanced_nodes(label, pos_arr, mat_arr, key_list):
        added = 0
        for i in range(len(pos_arr)):
            M4 = np.eye(4, dtype=np.float64)
            M4[:3, :3] = mat_arr[i]
            M4[:3, 3] = pos_arr[i]
            new_nodes.append({
                "name": f"{label}_{i:05d}",
                "mesh": key_list[i],
                "matrix": [float(x) for x in M4.T.reshape(-1)],
            })
            added += 1
        return added

    # Map USD prototype short names -> mesh index
    inst_proto_map = {pn: mi for pn, mi in proto_mesh_map.items() if pn not in static_names}

    # ---- B. Pyramid Grass_B (3,800 front-quadrant nodes across all pyramid tiers) ----
    pyr_grass_pis = [p for p in all_pis if p.GetName().startswith("Pyramid_Grass")]
    pg_recs = collect_category_instances(
        stage, pyr_grass_pis, inst_proto_map,
        lambda p_yup, _n: ((p_yup[:, 0] > -30.5) | (p_yup[:, 2] > -44.5)) & (cam_dist_cos(p_yup)[1] > 0.55),
    )
    pg_y = np.concatenate([
        ((np.asarray([rec[0][int(i)] for i in rec[5]], dtype=np.float64)[:, 2]) * 0.01)
        for rec in pg_recs
    ])
    pg_pick = height_stratified_sample(np.arange(len(pg_y), dtype=np.int64), pg_y, 3800, rng, bins=10)
    pg_pos, pg_mat, pg_keys = realize_subset(pg_recs, pg_pick, s_mult=[2.1, 1.9, 2.1])
    add_instanced_nodes("PyrGrass", pg_pos, pg_mat, pg_keys)
    print(f"Pyramid Grass: cand={len(pg_y)}, exported={len(pg_pos)}, Y=[{pg_pos[:,1].min():.2f}, {pg_pos[:,1].max():.2f}]")

    # ---- C. Foreground Meadow ----
    # Grass_B (2,200 nodes)
    gb_pis = [p for p in all_pis if p.GetName().startswith("Grass_B_")]
    gb_recs = collect_category_instances(
        stage, gb_pis, inst_proto_map,
        lambda p_yup, _n: (cam_dist_cos(p_yup)[0] < 48.0) & (cam_dist_cos(p_yup)[1] > 0.65),
    )
    gb_tot = sum(len(r[5]) for r in gb_recs)
    gb_pick = rng.choice(gb_tot, size=min(2200, gb_tot), replace=False) if gb_tot else np.empty(0, dtype=np.int64)
    gb_pos, gb_mat, gb_keys = realize_subset(gb_recs, gb_pick, s_mult=[2.1, 1.9, 2.1])
    add_instanced_nodes("GrassB", gb_pos, gb_mat, gb_keys)
    print(f"Foreground Grass_B: cand={gb_tot}, exported={len(gb_pos)}")

    # Grass_A (550 nodes)
    ga_pis = [p for p in all_pis if p.GetName().startswith("Grass_A_")]
    ga_recs = collect_category_instances(
        stage, ga_pis, inst_proto_map,
        lambda p_yup, _n: (cam_dist_cos(p_yup)[0] < 38.0) & (cam_dist_cos(p_yup)[1] > 0.65),
    )
    ga_tot = sum(len(r[5]) for r in ga_recs)
    ga_pick = rng.choice(ga_tot, size=min(550, ga_tot), replace=False) if ga_tot else np.empty(0, dtype=np.int64)
    ga_pos, ga_mat, ga_keys = realize_subset(ga_recs, ga_pick, s_mult=[1.8, 1.6, 1.8])
    add_instanced_nodes("GrassA", ga_pos, ga_mat, ga_keys)
    print(f"Foreground Grass_A: cand={ga_tot}, exported={len(ga_pos)}")

    # Shrub (700 nodes)
    sh_pis = [p for p in all_pis if p.GetName().startswith("Shrub_")]
    sh_recs = collect_category_instances(
        stage, sh_pis, inst_proto_map,
        lambda p_yup, _n: (cam_dist_cos(p_yup)[0] < 48.0) & (cam_dist_cos(p_yup)[1] > 0.60),
    )
    sh_tot = sum(len(r[5]) for r in sh_recs)
    sh_pick = rng.choice(sh_tot, size=min(700, sh_tot), replace=False) if sh_tot else np.empty(0, dtype=np.int64)
    sh_pos, sh_mat, sh_keys = realize_subset(sh_recs, sh_pick, s_mult=[1.5, 1.5, 1.5])
    add_instanced_nodes("Shrub", sh_pos, sh_mat, sh_keys)
    print(f"Foreground Shrub: cand={sh_tot}, exported={len(sh_pos)}")

    # ---- D. Seedlings & Trees ----
    # RiverSeedling (550 nodes)
    rs_pis = [p for p in all_pis if p.GetName().startswith("RiverSeedling_")]
    rs_recs = collect_category_instances(
        stage, rs_pis, inst_proto_map,
        lambda p_yup, _n: (cam_dist_cos(p_yup)[0] < 40.0) & (cam_dist_cos(p_yup)[1] > 0.60),
    )
    rs_tot = sum(len(r[5]) for r in rs_recs)
    rs_pick = rng.choice(rs_tot, size=min(550, rs_tot), replace=False) if rs_tot else np.empty(0, dtype=np.int64)
    rs_pos, rs_mat, rs_keys = realize_subset(rs_recs, rs_pick, s_mult=[1.25, 1.15, 1.25])
    add_instanced_nodes("RiverSeedling", rs_pos, rs_mat, rs_keys)
    print(f"RiverSeedling: cand={rs_tot}, exported={len(rs_pos)}")

    # Helper for priority + fill selection (framing trees + broader jungle canopy)
    def sample_trees(pis, target_n, max_dist, s_mult, label, cinematic_priority=False):
        recs = collect_category_instances(
            stage, pis, inst_proto_map,
            lambda p_yup, _n: (
                (cam_dist_cos(p_yup)[0] > 3.0) & (
                    ((cam_dist_cos(p_yup)[0] < max_dist) & (cam_dist_cos(p_yup)[1] > 0.22)) |
                    ((cam_dist_cos(p_yup)[0] < 48.0) & (cam_dist_cos(p_yup)[1] > -0.45))
                )
            ),
        )
        # Compute candidate positions and cinematic flags cleanly
        all_pts = []
        is_prio = []
        for rec in recs:
            p_sub = np.asarray([rec[0][int(i)] for i in rec[5]], dtype=np.float64)
            p_y = np.empty_like(p_sub)
            p_y[:, 0] = (p_sub[:, 0] - USD_CAM_OFFSET[0]) * 0.01
            p_y[:, 1] = p_sub[:, 2] * 0.01
            p_y[:, 2] = -(p_sub[:, 1] - USD_CAM_OFFSET[1]) * 0.01
            dist, cos_a = cam_dist_cos(p_y)
            pr = (dist < 32.0) & (cos_a > 0.10)
            if cinematic_priority and "Cinematic" in rec[6]:
                pr = pr | ((dist < 65.0) & (cos_a > 0.20))
            if label == "QueenForest":
                pr = pr | ((dist > 45.0) & (dist < 140.0) & (cos_a > 0.55) & (p_y[:, 0] < -20.0))
            all_pts.append(p_y)
            is_prio.append(pr)
        if not all_pts:
            print(f"{label}: cand=0, exported=0")
            return
        prio_mask = np.concatenate(is_prio)
        prio_idx = np.flatnonzero(prio_mask)
        rest_idx = np.flatnonzero(~prio_mask)
        if len(prio_idx) >= target_n:
            pick = prio_idx[rng.choice(len(prio_idx), size=target_n, replace=False)]
        else:
            need = min(target_n - len(prio_idx), len(rest_idx))
            fill = rest_idx[rng.choice(len(rest_idx), size=need, replace=False)] if need > 0 else np.empty(0, dtype=np.int64)
            pick = np.concatenate([prio_idx, fill])
        t_pos, t_mat, t_keys = realize_subset(recs, pick, s_mult=s_mult)
        add_instanced_nodes(label, t_pos, t_mat, t_keys)
        print(f"{label}: cand={len(prio_mask)} (prio={len(prio_idx)}), exported={len(t_pos)}")

    sap_pis = [p for p in all_pis if p.GetName().startswith("RiverSapling_")]
    sample_trees(sap_pis, 180, 110.0, [1.0, 1.0, 1.0], "RiverSapling", cinematic_priority=False)

    rf_pis = [p for p in all_pis if p.GetName().startswith("RiverForest_")]
    sample_trees(rf_pis, 235, 160.0, [1.0, 1.0, 1.0], "RiverForest", cinematic_priority=True)

    qf_pis = [p for p in all_pis if p.GetName().startswith("QueenForest_")]
    sample_trees(qf_pis, 55, 180.0, [1.0, 1.0, 1.0], "QueenForest", cinematic_priority=False)

    # Assemble glTF JSON
    total_bytes = len(bb.chunks)
    new_gltf = {
        "asset": old_g.get("asset", {"version": "2.0", "generator": "Aether OpenUSD Export"}),
        "scene": 0,
        "scenes": [{"nodes": list(range(len(new_nodes)))}],
        "nodes": new_nodes,
        "meshes": new_meshes,
        "materials": old_g["materials"],
        "textures": old_g.get("textures", []),
        "samplers": old_g.get("samplers", []),
        "images": old_g.get("images", []),
        "accessors": bb.accessors,
        "bufferViews": bb.buffer_views,
        "buffers": [{"uri": "JungleRuins.bin", "byteLength": total_bytes}],
    }
    if "extensionsUsed" in old_g:
        new_gltf["extensionsUsed"] = old_g["extensionsUsed"]

    with open(BIN_PATH, "wb") as f:
        f.write(bb.chunks)
    with open(GLTF_PATH, "w") as f:
        json.dump(new_gltf, f, separators=(",", ":"))

    tlas_est = sum(len(new_meshes[n["mesh"]]["primitives"]) for n in new_nodes)
    print(f"=== Export Complete ===")
    print(f"Bin size: {total_bytes / (1024*1024):.1f} MB")
    print(f"Meshes: {len(new_meshes)}, Nodes: {len(new_nodes)}, TLAS instances: {tlas_est}")


if __name__ == "__main__":
    main()
