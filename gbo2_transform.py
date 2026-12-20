#!/usr/bin/env python3
"""Unified BFANIMH multi-keyframe animation sampler & ac6_mechanisms.gd exporter for transforming GBO2 Mobile Suits (Zeta, ZZ, Unicorn NT-D, etc.)."""
import hashlib
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpk_tool
import gbo2_convert


def parse_bfanim_animated(anim_blob: bytes):
    """Parse a BFANIMH blob (both 6-byte f16 and 12-byte f32 channels, preserving tangents).
    Returns (max_frame, {skel_bone_idx: (base_9floats, {ch: [(frame, val, tan), ...]}, hi)})."""
    if not anim_blob or anim_blob[:7] != b"BFANIMH":
        return 0.0, {}
    _, tracks_off, kf_off, bmap_off = struct.unpack_from("<4Q", anim_blob, 0x20)
    nb, nt = struct.unpack_from("<2I", anim_blob, 0x40)
    hdr_frames = struct.unpack_from("<f", anim_blob, 0x54)[0]
    if nt == 0 or tracks_off + nt * 80 > len(anim_blob):
        return 0.0, {}
    bmap = struct.unpack_from(f"<{nb}H", anim_blob, bmap_off)
    out = {}
    max_frame = float(hdr_frames) if (0.0 < hdr_frames < 1000.0) else 0.0
    for bone_idx, raw_ti in enumerate(bmap):
        tr_idx = raw_ti & 0x1FFF
        hi = raw_ti >> 13
        if tr_idx == 0x1FFF or tr_idx >= nt:
            continue
        to = tracks_off + tr_idx * 80
        flags = struct.unpack_from("<I", anim_blob, to)[0]
        base9 = struct.unpack_from("<9f", anim_blob, to + 8)  # rx,ry,rz, tx,ty,tz, sx,sy,sz
        ch_kfs = {}
        for ch in range(9):
            blk, nk = struct.unpack_from("<HH", anim_blob, to + 0x2C + ch * 4)
            if nk <= 0:
                continue
            base = kf_off + blk * 16
            is_f32 = bool(flags & (1 << ch))
            kfs = []
            if is_f32:
                if base + nk * 12 <= len(anim_blob):
                    for ki in range(nk):
                        fr, val, tan = struct.unpack_from("<3f", anim_blob, base + ki * 12)
                        if not (math.isnan(fr) or math.isnan(val)):
                            if math.isnan(tan) or math.isinf(tan):
                                tan = 0.0
                            kfs.append((float(fr), float(val), float(tan)))
                            if fr > max_frame and fr < 1000.0:
                                max_frame = float(fr)
            else:
                if base + nk * 6 <= len(anim_blob):
                    for ki in range(nk):
                        fr, val, tan = struct.unpack_from("<Hee", anim_blob, base + ki * 6)
                        if not math.isnan(val):
                            if math.isnan(tan) or math.isinf(tan):
                                tan = 0.0
                            kfs.append((float(fr), float(val), float(tan)))
                            if fr > max_frame and fr < 1000.0:
                                max_frame = float(fr)
            if kfs:
                ch_kfs[ch] = kfs
        out[bone_idx] = (base9, ch_kfs, hi)
    return max_frame, out


def eval_channel(kfs, t: float) -> float:
    """Evaluate BFANIMH keyframe curve (supports duplicate-frame broken tangents + cubic Hermite)."""
    if t <= kfs[0][0]:
        return kfs[0][1]
    if t >= kfs[-1][0]:
        return kfs[-1][1]
    # Find last keyframe with frame <= t and first keyframe with frame > t
    i0 = 0
    for i in range(len(kfs)):
        if kfs[i][0] <= t:
            i0 = i
        else:
            break
    i1 = min(i0 + 1, len(kfs) - 1)
    t0, v0, m0 = kfs[i0]
    t1, v1, m1 = kfs[i1]
    dt = t1 - t0
    if dt <= 1e-6:
        return v0
    u = (t - t0) / dt
    # Cubic Hermite spline with original tangents (clamped safely if overshoot is extreme)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    val = h00 * v0 + h10 * (m0 * dt) + h01 * v1 + h11 * (m1 * dt)
    lo, hi_v = min(v0, v1), max(v0, v1)
    margin = max(abs(v1 - v0) * 0.5, 5.0)
    if val < lo - margin or val > hi_v + margin:
        return v0 + (v1 - v0) * u
    return val


def load_clip_from_fpk(fpk: bytes, ln_name: str, un_name: str):
    """Return (max_frame, {bone_name: (base9, ch_kfs)}) combining lower & upper body clips."""
    _, cnt, tbl_off, data_off = struct.unpack_from("<4sIII", fpk, 0)
    blobs = {}
    skel_blob = None
    for i in range(cnt):
        raw = fpk[tbl_off + i * 80 : tbl_off + (i + 1) * 80]
        name = raw[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        off, sz, _, _ = struct.unpack_from("<4I", raw, 64)
        if name in (ln_name, un_name):
            blobs[name] = fpk[data_off + off : data_off + off + sz]
        elif name.endswith("_skel.bin"):
            skel_blob = fpk[data_off + off : data_off + off + sz]
    if not skel_blob:
        return 0, {}
    sk_sort_off = struct.unpack_from("<Q", skel_blob, 0x30)[0]
    sk_names = gbo2_convert.read_sort_names(skel_blob, sk_sort_off)
    mf = 0.0
    by_name = {}
    for key in (ln_name, un_name):
        if key in blobs:
            m, trs = parse_bfanim_animated(blobs[key])
            if m > mf:
                mf = m
            for bi, data in trs.items():
                bn = sk_names.get(bi)
                if bn:
                    by_name[bn] = data
    return mf, by_name


def row_mat_to_godot_t12(m):
    """Convert a 16-float row-vector DirectX world matrix (rotated 180 deg around Y to face +Z)
    into Godot Transform3D 12-float list [bx.x,bx.y,bx.z, by.x,by.y,by.z, bz.x,bz.y,bz.z, ox,oy,oz]."""
    # Left-multiply by diag(-1, 1, -1, 1) and right-multiply by diag(-1, 1, -1, 1) for 180-deg Y rotation:
    # Since exhibit vertices are rotated by R_y(180): p' = p * R, and world matrix M' = R^-1 * M * R,
    # Wait: p_bind' = p_bind * R, p_world' = p_world * R = p_bind * M_inv * M_world * R = p_bind' * (R * M_inv * R) * (R * M_world * R)
    # So BOTH rest and pose world matrices get conjugated: M' = R * M * R where R = diag(-1, 1, -1, 1)!
    # In row-vector form: row i is basis axis i (for i=0,1,2), row 3 is origin!
    # Multiplying M by R on both sides flips sign of elements where (row in {0,2}) XOR (col in {0,2}), and flips origin x, z!
    s = [-1.0, 1.0, -1.0, 1.0]
    # Note: for origin (row 3), s[3]=+1, so col 0 and col 2 get flipped (-ox, +oy, -oz)!
    return [
        m[0]  * s[0] * s[0], m[1]  * s[0] * s[1], m[2]  * s[0] * s[2],
        m[4]  * s[1] * s[0], m[5]  * s[1] * s[1], m[6]  * s[1] * s[2],
        m[8]  * s[2] * s[0], m[9]  * s[2] * s[1], m[10] * s[2] * s[2],
        m[12] * s[0],        m[13] * s[1],        m[14] * s[2],
    ]


def eval_skeleton_world_mats(mdl: bytes, clip_by_name: dict, frame_t: float, use_full_anim_trans: bool = True):
    """Evaluate all BFMDLNODE world matrices at time frame_t."""
    node_off = struct.unpack_from("<Q", mdl, 0x30)[0]
    node_cnt = struct.unpack_from("<I", mdl, 0xA0)[0]
    parent_tbl_off = struct.unpack_from("<Q", mdl, 0x80)[0]
    sort_off = struct.unpack_from("<Q", mdl, 0x90)[0]
    parents = struct.unpack_from(f"<{node_cnt}h", mdl, parent_tbl_off)
    idx_to_name = gbo2_convert.read_sort_names(mdl, sort_off)

    local_mats = []
    for i in range(node_cnt):
        o = node_off + i * 0xD0
        sx, sy, sz = struct.unpack_from("<3f", mdl, o + 0x10)
        tx, ty, tz = struct.unpack_from("<3f", mdl, o + 0x20)
        rx, ry, rz = struct.unpack_from("<3f", mdl, o + 0x30)
        bn = idx_to_name.get(i, "")
        if clip_by_name and bn in clip_by_name:
            base9, ch_kfs, hi = clip_by_name[bn]
            vals = list(base9)
            for ch, kfs in ch_kfs.items():
                vals[ch] = base9[ch] + eval_channel(kfs, frame_t)
            prx, pry, prz, ptx, pty, ptz, psx, psy, psz = vals
            if not use_full_anim_trans:
                if bn and bn != "Root":
                    # Apply hangar/armed pose rotation to all non-root bones while preserving each MS's bind_t.
                    # Only LeftShield uses pose_t so shields sit tightly on the forearm.
                    if bn == "LeftShield" and (abs(ptx) > 1e-4 or abs(pty) > 1e-4 or abs(ptz) > 1e-4):
                        local_mats.append(gbo2_convert.mat4_trs_deg(ptx, pty, ptz, prx, pry, prz, sx, sy, sz))
                    else:
                        local_mats.append(gbo2_convert.mat4_trs_deg(tx, ty, tz, prx, pry, prz, sx, sy, sz))
                else:
                    local_mats.append(gbo2_convert.mat4_trs_deg(tx, ty, tz, rx, ry, rz, sx, sy, sz))
            else:
                # For transforming clips: keep bind_t when track has no translation data (hi & 2 == 0 and zero base9 trans)
                has_trans = bool(hi & 0x2) or (3 in ch_kfs) or (4 in ch_kfs) or (5 in ch_kfs) or (abs(ptx) > 1e-4 or abs(pty) > 1e-4 or abs(ptz) > 1e-4)
                if not has_trans:
                    ptx, pty, ptz = tx, ty, tz
                local_mats.append(gbo2_convert.mat4_trs_deg(ptx, pty, ptz, prx, pry, prz, psx, psy, psz))
        else:
            local_mats.append(gbo2_convert.mat4_trs_deg(tx, ty, tz, rx, ry, rz, sx, sy, sz))

    world_mats = [None] * node_cnt
    def get_world(idx):
        if world_mats[idx] is not None:
            return world_mats[idx]
        p = parents[idx]
        if p < 0 or p >= node_cnt or p == idx:
            world_mats[idx] = local_mats[idx]
        else:
            world_mats[idx] = gbo2_convert.mat4_mul(local_mats[idx], get_world(p))
        return world_mats[idx]

    for i in range(node_cnt):
        get_world(i)
    return world_mats


def convert_transforming_ms(code: str, exhibit_id: int, game_dir: str, anim_pack: str, attached_weapons: list, toc_index: dict, cpk_file, tmp_dir: str):
    mdl_e = toc_index[(f"unit/ms/{code}", f"{code}_Mdl.bin")]
    vtx_e = toc_index[(f"unit/ms/{code}", f"{code}_Vtx.bin")]
    tex_e = toc_index[(f"unit/ms/{code}", f"{code}_Tex.bin")]
    bfcc_e = toc_index.get(("color_change/bfcc/unit", f"{code}_bfcc.fpk"))
    fpk_e = toc_index[("unit/ms/cmn_anim", f"{anim_pack}_anim.fpk")]

    mdl = cpk_tool.extract_entry(cpk_file, mdl_e)
    vtx = cpk_tool.extract_entry(cpk_file, vtx_e)
    tex = cpk_tool.extract_entry(cpk_file, tex_e)
    fpk = cpk_tool.extract_entry(cpk_file, fpk_e)

    node_off = struct.unpack_from("<Q", mdl, 0x30)[0]
    mesh_off = struct.unpack_from("<Q", mdl, 0x38)[0]
    sub_off = struct.unpack_from("<Q", mdl, 0x40)[0]
    mat_off, tex_off = struct.unpack_from("<QQ", mdl, 0x70)
    bone_pal_off = struct.unpack_from("<Q", mdl, 0x88)[0]
    sort_off = struct.unpack_from("<Q", mdl, 0x90)[0]
    node_cnt, mesh_cnt, sub_cnt, mat_cnt = struct.unpack_from("<4I", mdl, 0xA0)
    lod_off = struct.unpack_from("<Q", mdl, 0x50)[0]
    _, _, _, tex_cnt = struct.unpack_from("<4I", mdl, 0xB0)

    idx_to_name = gbo2_convert.read_sort_names(mdl, sort_off)
    name_to_idx = {v: k for k, v in idx_to_name.items()}
    bone_names = [idx_to_name.get(i, f"Bone_{i}") for i in range(node_cnt)]

    # Bind world matrices (rest pose in exhibit space — note o+0x50 is LOCAL, o+0x90 is inv-bind-world!)
    bind_world = eval_skeleton_world_mats(mdl, {}, 0.0)
    rest_t12 = [row_mat_to_godot_t12(m) for m in bind_world]

    # Official GBO2 Hangar standing pose (a0_pose_fa0)
    _, pose_clip = load_clip_from_fpk(fpk, "a0_pose_fa0_ln_anim.bin", "a0_pose_fa0_un_anim.bin")
    if not pose_clip:
        _, pose_clip = load_clip_from_fpk(fpk, "a0_base_fa0_ln_anim.bin", "a0_base_fa0_un_anim.bin")
    pose_world = eval_skeleton_world_mats(mdl, pose_clip, 0.0, use_full_anim_trans=False)
    display_pose_t12 = [row_mat_to_godot_t12(m) for m in pose_world]

    # Transformation clips:
    # 1) MS <-> MA (a0_trns_fa0/fa1 & a0_trns_fb0/fb1)
    # 2) Awakening / NT-D armor unfold (a0_awak_fa0/fa1 & a0_awak_fb0/fb1)
    clip_mode = "trns"
    mf_fa0, trns_fa0 = load_clip_from_fpk(fpk, "a0_trns_fa0_ln_anim.bin", "a0_trns_fa0_un_anim.bin")
    if trns_fa0 and mf_fa0 > 0:
        mf_fa1, trns_fa1 = load_clip_from_fpk(fpk, "a0_trns_fa1_ln_anim.bin", "a0_trns_fa1_un_anim.bin")
        mf_fb0, trns_fb0 = load_clip_from_fpk(fpk, "a0_trns_fb0_ln_anim.bin", "a0_trns_fb0_un_anim.bin")
        mf_fb1, trns_fb1 = load_clip_from_fpk(fpk, "a0_trns_fb1_ln_anim.bin", "a0_trns_fb1_un_anim.bin")
    else:
        clip_mode = "awak"
        mf_fa0, trns_fa0 = load_clip_from_fpk(fpk, "a0_awak_fa0_ln_anim.bin", "a0_awak_fa0_un_anim.bin")
        if not trns_fa0 or mf_fa0 <= 0:
            return None
        mf_fa1, trns_fa1 = load_clip_from_fpk(fpk, "a0_awak_fa1_ln_anim.bin", "a0_awak_fa1_un_anim.bin")
        mf_fb0, trns_fb0 = load_clip_from_fpk(fpk, "a0_awak_fb0_ln_anim.bin", "a0_awak_fb0_un_anim.bin")
        mf_fb1, trns_fb1 = load_clip_from_fpk(fpk, "a0_awak_fb1_ln_anim.bin", "a0_awak_fb1_un_anim.bin")

    # Export geometry in BIND POSE with per-vertex skinning (rig=0, skin_offset)!
    # We reuse gbo2_convert's material/texture pipeline by calling a helper that writes bind-pose + skin_offset
    bin_chunks = bytearray()
    surfaces = []
    min_b, max_b = [1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]

    def append_rigged_model(m_code, m_mdl, m_vtx, m_tex, m_bfcc, fixed_bone_idx=None, fixed_local_mat=None):
        _, m_mesh_off, m_sub_off = struct.unpack_from("<QQQ", m_mdl, 0x30)
        m_mat_off, m_tex_off = struct.unpack_from("<QQ", m_mdl, 0x70)
        m_pal_off = struct.unpack_from("<Q", m_mdl, 0x88)[0]
        _, m_mcnt, m_scnt, m_matcnt = struct.unpack_from("<4I", m_mdl, 0xA0)
        m_lod_off = struct.unpack_from("<Q", m_mdl, 0x50)[0]
        _, _, _, m_tcnt = struct.unpack_from("<4I", m_mdl, 0xB0)
        s0, c0 = struct.unpack_from("<HH", m_mdl, m_lod_off + 16)
        if c0 == 0 or s0 + c0 > m_mcnt:
            s0, c0 = 0, min(3, m_mcnt)

        lod0_subs, sub_pal, sub_mnode, sub_is_psycho = [], {}, {}, {}
        m_nc = struct.unpack_from("<I", m_mdl, 0xA0)[0]
        m_parent_off = struct.unpack_from("<Q", m_mdl, 0x80)[0]
        m_parents = struct.unpack_from(f"<{m_nc}h", m_mdl, m_parent_off) if m_nc > 0 else ()
        m_sort_bones = gbo2_convert.read_sort_names(m_mdl, struct.unpack_from("<Q", m_mdl, 0x90)[0])
        is_shield_mdl = m_code.startswith("sh_")
        kept_shield = False
        for mi in range(s0, s0 + c0):
            mo = m_mesh_off + mi * 0x40
            _, mn, ss, sc, pc, po = struct.unpack_from("<6H", m_mdl, mo + 0x10)
            m_node_name = m_sort_bones.get(mn, "")
            mn_low = m_node_name.lower()
            p_idx = m_parents[mn] if (0 <= mn < len(m_parents)) else -1
            p_low = m_sort_bones.get(p_idx, "").lower()
            # Native BFMDLNODE parent check: skip MA-only swap groups (Lo0_change_ma*), damage/dummy overlays; keep normal obj_bk00/obj_hd00!
            if p_low.startswith("lo0_change_ma") or "dmmy" in mn_low or "break" in mn_low or (m_code == "ad_gtk_00" and mn_low == "obj_up02"):
                continue
            if m_code == "yjf_00" and (m_node_name.endswith("_G") or m_node_name.endswith("_S")):
                continue
            if is_shield_mdl:
                if any(k in mn_low for k in ("decal", "dc", "daca", "polysurface", "_b0", "_b1", "dmg", "dama")):
                    continue
                if kept_shield:
                    continue
                kept_shield = True
            is_psycho = m_node_name.startswith(("obj_EmiD", "obj_EmiY"))
            pal = struct.unpack_from(f"<{pc}H", m_mdl, m_pal_off + po) if pc > 0 else ()
            for si in range(ss, min(ss + sc, m_scnt)):
                lod0_subs.append(si)
                sub_pal[si] = pal
                sub_mnode[si] = mn
                sub_is_psycho[si] = is_psycho

        t_tbl = [struct.unpack_from("<4I", m_mdl, m_tex_off + ti * 16)[:2] for ti in range(m_tcnt)]
        m_sort = struct.unpack_from("<Q", m_mdl, 0x98)[0]
        m_names = gbo2_convert.read_sort_names(m_mdl, m_sort)
        emi_db = gbo2_convert.get_emissive_db()
        m2b, bfiles = gbo2_convert.extract_bfcc(cpk_file, m_bfcc)
        s0_to_b = {}
        for mi in range(m_matcnt):
            s0i = struct.unpack_from("<H", m_mdl, m_mat_off + mi * 0x210 + 0x10)[0]
            if mi in m2b and s0i < len(t_tbl):
                s0_to_b[s0i] = m2b[mi]
        for mi in range(m_matcnt):
            if mi not in m2b:
                s0i = struct.unpack_from("<H", m_mdl, m_mat_off + mi * 0x210 + 0x10)[0]
                if s0i in s0_to_b:
                    m2b[mi] = s0_to_b[s0i]

        paint_rel = f"paint/{m_code}"
        paint_abs = os.path.join(game_dir, "assets", paint_rel)
        os.makedirs(paint_abs, exist_ok=True)
        mat_tex, ao_cache = {}, {}
        for mat_idx in sorted(set(m_mdl[m_sub_off + si * 0x90 + 0x3D] for si in lod0_subs)):
            if mat_idx >= m_matcnt:
                continue
            mo = m_mat_off + mat_idx * 0x210
            slots = [struct.unpack_from("<H", m_mdl, mo + 0x10 + s * 0x20)[0] for s in range(8)]
            diff_rel = norm_rel = metal_rel = rough_rel = ""
            ao_arr = None
            if slots[1] < len(t_tbl) and t_tbl[slots[1]][1] > 512:
                toff, tsz = t_tbl[slots[1]]
                pn = f"{m_code}_nrm_{slots[1]:02d}.png"
                pa = os.path.join(paint_abs, pn)
                if slots[1] in ao_cache:
                    ao_arr = ao_cache[slots[1]]
                    norm_rel = f"{paint_rel}/{pn}"
                else:
                    ao_arr = gbo2_convert.unpack_gbo2_normal_and_ao(m_tex[toff : toff + tsz], pa, tmp_dir, f"{m_code}_n{slots[1]}")
                    ao_cache[slots[1]] = ao_arr
                    if os.path.exists(pa):
                        norm_rel = f"{paint_rel}/{pn}"
            mname_pre = m_names.get(mat_idx, "")
            is_emi_mat = mname_pre.startswith("emi_id") and mname_pre[6:].isdigit()
            if mat_idx in m2b and not is_emi_mat:
                bi = m2b[mat_idx]
                cn = f"{m_code}_{bi:02d}_col.DDS"
                if cn not in bfiles and bi == 0 and f"{m_code}_col.DDS" in bfiles:
                    cn = f"{m_code}_col.DDS"
                if cn in bfiles:
                    pn = f"{m_code}_bfcc_{bi:02d}_col.png"
                    pa_c = os.path.join(paint_abs, pn)
                    if ao_arr is not None or not os.path.exists(pa_c):
                        if gbo2_convert.save_albedo_with_ao(bfiles[cn], ao_arr, pa_c, tmp_dir, f"{m_code}_b{bi}"):
                            diff_rel = f"{paint_rel}/{pn}"
                    else:
                        diff_rel = f"{paint_rel}/{pn}"
                gn = f"{m_code}_{bi:02d}_gloss.DDS"
                if gn not in bfiles and bi == 0 and f"{m_code}_gloss.DDS" in bfiles:
                    gn = f"{m_code}_gloss.DDS"
                if gn in bfiles:
                    mn_p, rn_p = f"{m_code}_bfcc_{bi:02d}_metal.png", f"{m_code}_bfcc_{bi:02d}_rough.png"
                    if gbo2_convert.unpack_gbo2_gloss_pbr(bfiles[gn], os.path.join(paint_abs, mn_p), os.path.join(paint_abs, rn_p), tmp_dir, f"{m_code}_g{bi}"):
                        metal_rel, rough_rel = f"{paint_rel}/{mn_p}", f"{paint_rel}/{rn_p}"
            if not diff_rel and slots[0] < len(t_tbl) and t_tbl[slots[0]][1] > 512:
                toff, tsz = t_tbl[slots[0]]
                pn = f"{m_code}_tex_{slots[0]:02d}.png"
                if gbo2_convert.save_albedo_with_ao(m_tex[toff : toff + tsz], ao_arr, os.path.join(paint_abs, pn), tmp_dir, f"{m_code}_t{slots[0]}"):
                    diff_rel = f"{paint_rel}/{pn}"
            mname = m_names.get(mat_idx, "")
            emi_info = None
            if mname.startswith("emi_id") and mname[6:].isdigit():
                sn = int(mname[6:]) - 1
                emi_info = emi_db.get((m_code, sn)) or (emi_db.get((m_code, 0)) if sn == 0 else None)
                if emi_info:
                    wa = os.path.join(paint_abs, "_shared_emissive_white.png")
                    if not os.path.exists(wa):
                        gbo2_convert.Image.new("RGB", (8, 8), (255, 255, 255)).save(wa)
                    if not diff_rel:
                        diff_rel = f"{paint_rel}/_shared_emissive_white.png"
            is_glass = (
                (not diff_rel)
                and (not emi_info)
                and bool(norm_rel)
                and any(k in mname.lower() for k in ("visor", "glass", "clear", "canopy"))
            )
            if is_glass:
                ga = os.path.join(paint_abs, "_shared_visor_glass.png")
                if not os.path.exists(ga):
                    gbo2_convert.Image.new("RGBA", (16, 16), (255, 255, 255, 255)).save(ga)
                diff_rel = f"{paint_rel}/_shared_visor_glass.png"
            is_decal = (not diff_rel) and (not emi_info) and (slots[0] == 65535 or (not norm_rel and slots[0] < len(t_tbl) and t_tbl[slots[0]][1] <= 512))
            mat_tex[mat_idx] = {
                "diffuse": diff_rel, "normal": norm_rel, "metallic_texture": metal_rel, "roughness_texture": rough_rel,
                "is_glass": is_glass, "emissive": emi_info, "emissive_tex": f"{paint_rel}/_shared_emissive_white.png" if emi_info else "", "skip": is_decal,
            }

        av = at = 0
        for si in lod0_subs:
            so = m_sub_off + si * 0x90
            st = m_mdl[so + 0x3C]
            mi = m_mdl[so + 0x3D]
            m_info = mat_tex.get(mi, {"skip": True})
            if m_info["skip"]:
                continue
            idx_off, vtx_off = struct.unpack_from("<II", m_mdl, so + 0x40)
            attrs = struct.unpack_from("<8I", m_mdl, so + 0x50)
            tri_cnt, vtx_cnt = struct.unpack_from("<II", m_mdl, so + 0x80)
            if tri_cnt == 0 or vtx_cnt == 0:
                continue
            uv_rel = attrs[1] - vtx_off
            if uv_rel < 12 or uv_rel + 4 > st:
                uv_rel = 12
            idx_cnt = tri_cnt * 3
            sub_flags = struct.unpack_from("<I", m_mdl, so + 0x10)[0]
            is_u32_idx = bool(sub_flags & 0x10000) or (vtx_cnt > 65535)
            raw_indices = struct.unpack_from(f"<{idx_cnt}{'I' if is_u32_idx else 'H'}", m_vtx, idx_off)
            pal = sub_pal.get(si, ())
            sub_b48 = struct.unpack_from("<4H", m_mdl, so + 0x48)

            if fixed_bone_idx is not None:
                # Skip extended combat wire/anchor/grapple cables (> 25m local span) when attached to an MS
                wmin = [1e9, 1e9, 1e9]; wmax = [-1e9, -1e9, -1e9]
                for vi in range(0, vtx_cnt, max(1, vtx_cnt // 64)):
                    px0, py0, pz0 = struct.unpack_from("<3f", m_vtx, vtx_off + vi * st)
                    if px0 < wmin[0]: wmin[0] = px0
                    if py0 < wmin[1]: wmin[1] = py0
                    if pz0 < wmin[2]: wmin[2] = pz0
                    if px0 > wmax[0]: wmax[0] = px0
                    if py0 > wmax[1]: wmax[1] = py0
                    if pz0 > wmax[2]: wmax[2] = pz0
                if max(wmax[0] - wmin[0], wmax[1] - wmin[1], wmax[2] - wmin[2]) > 25.0:
                    continue

            positions, uvs, bones4, weights4 = [], [], [], []
            for vi in range(vtx_cnt):
                vo = vtx_off + vi * st
                px, py, pz = struct.unpack_from("<3f", m_vtx, vo)
                if fixed_bone_idx is not None:
                    # Transform weapon local pos (including optional MOUNTPOS offset) into MS bind-pose exhibit space
                    if fixed_local_mat is not None:
                        px, py, pz = gbo2_convert.vec3_mul_mat4(px, py, pz, fixed_local_mat)
                    px, py, pz = gbo2_convert.vec3_mul_mat4(px, py, pz, bind_world[fixed_bone_idx])
                    bones4.append((fixed_bone_idx, 0, 0, 0))
                    weights4.append((1.0, 0.0, 0.0, 0.0))
                elif st == 32 and len(pal) > 0:
                    bi0, bi1, bi2, bi3 = m_vtx[vo + 12], m_vtx[vo + 13], m_vtx[vo + 14], m_vtx[vo + 15]
                    bw0, bw1, bw2, bw3 = m_vtx[vo + 16], m_vtx[vo + 17], m_vtx[vo + 18], m_vtx[vo + 19]
                    ws = float(bw0 + bw1 + bw2 + bw3) or 1.0
                    bones4.append((
                        pal[bi0] if bi0 < len(pal) else 0,
                        pal[bi1] if bi1 < len(pal) else 0,
                        pal[bi2] if bi2 < len(pal) else 0,
                        pal[bi3] if bi3 < len(pal) else 0,
                    ))
                    weights4.append((bw0 / ws, bw1 / ws, bw2 / ws, bw3 / ws))
                elif st == 28 and len(pal) > 0:
                    bw0, bw1, bw2, bw3 = m_vtx[vo + 12], m_vtx[vo + 13], m_vtx[vo + 14], m_vtx[vo + 15]
                    ws = float(bw0 + bw1 + bw2 + bw3) or 1.0
                    bones4.append((
                        pal[sub_b48[0]] if sub_b48[0] < len(pal) else 0,
                        pal[sub_b48[1]] if sub_b48[1] < len(pal) else 0,
                        pal[sub_b48[2]] if sub_b48[2] < len(pal) else 0,
                        pal[sub_b48[3]] if sub_b48[3] < len(pal) else 0,
                    ))
                    weights4.append((bw0 / ws, bw1 / ws, bw2 / ws, bw3 / ws))
                else:
                    b0 = sub_b48[0]
                    ni = pal[b0] if (len(pal) > 0 and b0 < len(pal)) else sub_mnode.get(si, 0)
                    bones4.append((ni if ni < node_cnt else 0, 0, 0, 0))
                    weights4.append((1.0, 0.0, 0.0, 0.0))

                px, pz = -px, -pz
                positions.append((px, py, pz))
                if px < min_b[0]: min_b[0] = px
                if py < min_b[1]: min_b[1] = py
                if pz < min_b[2]: min_b[2] = pz
                if px > max_b[0]: max_b[0] = px
                if py > max_b[1]: max_b[1] = py
                if pz > max_b[2]: max_b[2] = pz
                u, vc = struct.unpack_from("<2e", m_vtx, vo + uv_rel)
                uvs.append((0.0 if (math.isnan(u) or math.isinf(u)) else u, 0.0 if (math.isnan(vc) or math.isinf(vc)) else vc))

            normals = gbo2_convert.compute_smooth_normals(positions, raw_indices)
            surf_off = len(bin_chunks)
            for px, py, pz in positions:
                bin_chunks.extend(struct.pack("<3f", px, py, pz))
            for nx, ny, nz in normals:
                bin_chunks.extend(struct.pack("<3f", nx, ny, nz))
            for u, vc in uvs:
                bin_chunks.extend(struct.pack("<2f", u, vc))
            for u, vc in uvs:
                bin_chunks.extend(struct.pack("<2f", u, vc))
            for t in range(0, idx_cnt, 3):
                bin_chunks.extend(struct.pack("<3i", raw_indices[t], raw_indices[t + 2], raw_indices[t + 1]))

            skin_off = len(bin_chunks)
            for b in bones4:
                bin_chunks.extend(struct.pack("<4i", *b))
            for w in weights4:
                bin_chunks.extend(struct.pack("<4f", *w))

            s_doc = {
                "name": f"{m_code}_sub{si:02d}_m{mi:02d}",
                "offset": surf_off,
                "skin_offset": skin_off,
                "rig": 0,
                "vertices": vtx_cnt,
                "indices": idx_cnt,
                "diffuse": m_info["diffuse"],
                "decal": "",
                "alpha": bool(m_info.get("is_glass", False)),
            }
            if m_info.get("is_glass"):
                s_doc["glass_shader"] = True
                s_doc["blend_mode"] = "alpha"
                s_doc["disable_depth_write"] = True
                s_doc["albedo_color"] = [0.50, 0.84, 1.0, 0.16]
                s_doc["roughness"] = 0.02
                s_doc["metallic"] = 0.20
                s_doc["specular"] = 1.0
            if m_info.get("emissive"):
                er, eg, eb, ei = m_info["emissive"]
                s_doc["emission"] = m_info["emissive_tex"]
                s_doc["emission_color"] = [round(er, 3), round(eg, 3), round(eb, 3)]
                s_doc["emission_energy"] = round(ei * 2.4, 2)
                s_doc["albedo_color"] = [round(er, 3), round(eg, 3), round(eb, 3), 1.0]
            elif sub_is_psycho.get(si, False):
                wa = os.path.join(paint_abs, "_shared_emissive_white.png")
                if not os.path.exists(wa):
                    gbo2_convert.Image.new("RGB", (8, 8), (255, 255, 255)).save(wa)
                if m_code.startswith("uga"):
                    pc = [0.10, 1.00, 0.48]
                elif m_code.startswith(("ugp", "phx")):
                    pc = [0.14, 0.65, 1.00]
                elif m_code.startswith(("bns", "bsn")):
                    pc = [1.00, 0.56, 0.08]
                else:
                    pc = [1.00, 0.12, 0.18]
                s_doc["emission"] = f"{paint_rel}/_shared_emissive_white.png"
                s_doc["emission_color"] = pc
                s_doc["emission_energy"] = 2.8
                s_doc["albedo_color"] = [pc[0], pc[1], pc[2], 1.0]
            if m_info["normal"]:
                s_doc["normal"] = m_info["normal"]
            if m_info.get("metallic_texture"):
                s_doc["metallic_texture"] = m_info["metallic_texture"]
            if m_info.get("roughness_texture"):
                s_doc["roughness_texture"] = m_info["roughness_texture"]
            surfaces.append(s_doc)
            av += vtx_cnt; at += tri_cnt
        return av, at

    tv, tt = append_rigged_model(code, mdl, vtx, tex, bfcc_e, fixed_bone_idx=None)
    for att in attached_weapons:
        wc, bn = att[0], att[1]
        bi = name_to_idx.get(bn)
        if bi is None:
            continue
        wm_e = toc_index.get((f"weapon/ms/{wc}", f"{wc}_Mdl.bin"))
        wv_e = toc_index.get((f"weapon/ms/{wc}", f"{wc}_Vtx.bin"))
        wt_e = toc_index.get((f"weapon/ms/{wc}", f"{wc}_Tex.bin"))
        wb_e = toc_index.get(("color_change/bfcc/weapon", f"{wc}_bfcc.fpk"))
        if wm_e and wv_e and wt_e:
            flm = None
            if len(att) >= 9:
                tx, ty, tz, rx, ry, rz, sc = att[2], att[3], att[4], att[5], att[6], att[7], att[8]
                if sc <= 0.0:
                    sc = 1.0
                if abs(tx) > 1e-5 or abs(ty) > 1e-5 or abs(tz) > 1e-5 or abs(rx) > 1e-4 or abs(ry) > 1e-4 or abs(rz) > 1e-4 or abs(sc - 1.0) > 1e-4:
                    flm = gbo2_convert.mat4_trs_deg(tx, ty, tz, rx, ry, rz, sc, sc, sc)
            av, at = append_rigged_model(
                wc,
                cpk_tool.extract_entry(cpk_file, wm_e),
                cpk_tool.extract_entry(cpk_file, wv_e),
                cpk_tool.extract_entry(cpk_file, wt_e),
                wb_e,
                fixed_bone_idx=bi,
                fixed_local_mat=flm,
            )
            tv += av; tt += at

    # Sample MS -> MA (fa0 + fa1) and MA -> MS (fb0 + fb1, or reversed to_ma)
    gd_dir = os.path.join(game_dir, "godot-data")
    os.makedirs(gd_dir, exist_ok=True)
    to_ma_frames = []
    for fi in range(int(round(mf_fa0)) + 1):
        wm = eval_skeleton_world_mats(mdl, trns_fa0, float(fi), use_full_anim_trans=True)
        to_ma_frames.append([row_mat_to_godot_t12(m) for m in wm])
    if trns_fa1 and mf_fa1 > 0:
        for fi in range(1, int(round(mf_fa1)) + 1):
            wm = eval_skeleton_world_mats(mdl, trns_fa1, float(fi), use_full_anim_trans=True)
            to_ma_frames.append([row_mat_to_godot_t12(m) for m in wm])

    to_ms_frames = []
    if trns_fb0 and trns_fb1 and mf_fb1 > 0:
        for fi in range(int(round(mf_fb0)) + 1):
            wm = eval_skeleton_world_mats(mdl, trns_fb0, float(fi), use_full_anim_trans=True)
            to_ms_frames.append([row_mat_to_godot_t12(m) for m in wm])
        for fi in range(1, int(round(mf_fb1)) + 1):
            wm = eval_skeleton_world_mats(mdl, trns_fb1, float(fi), use_full_anim_trans=True)
            to_ms_frames.append([row_mat_to_godot_t12(m) for m in wm])
    else:
        to_ms_frames = list(reversed(to_ma_frames))

    def write_clip_bin(rel_path, frame_list):
        buf = bytearray()
        for fr in frame_list:
            for t12 in fr:
                buf.extend(struct.pack("<12f", *t12))
        with open(os.path.join(game_dir, rel_path), "wb") as f:
            f.write(buf)

    to_ma_rel = f"godot-data/{exhibit_id:02d}_to_ma.bin"
    to_ms_rel = f"godot-data/{exhibit_id:02d}_to_ms.bin"
    write_clip_bin(to_ma_rel, to_ma_frames)
    write_clip_bin(to_ms_rel, to_ms_frames)
    n_ma = len(to_ma_frames)
    n_ms = len(to_ms_frames)

    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.bin"), "wb") as f:
        f.write(bin_chunks)
    if clip_mode == "awak":
        # Native a0_awak_fa0/fa1 is the Awakening activation emote (not an NT-D armor unfold;
        # Unicorn/Banshee TFCtrl armor opening is runtime-driven in MSGBO2.exe rather than a BFANIMH clip).
        clips_meta = [
            {
                "label": "觉醒演出：激活姿态 (Awakening)",
                "source_clip": "awak_fwd",
                "path": to_ma_rel,
                "frames": n_ma,
                "frame_duration": 1.0 / 30.0,
                "bounds": [min_b, max_b],
            },
        ]
    else:
        ma_name = "穿波机 (MA)" if code.startswith("zet_") else "MA 形态"
        lbl_fwd, lbl_rev = f"变形：MS → {ma_name}", f"变形：{ma_name} → MS"
        clips_meta = [
            {
                "label": lbl_fwd,
                "source_clip": f"{clip_mode}_fwd",
                "path": to_ma_rel,
                "frames": n_ma,
                "frame_duration": 1.0 / 30.0,
                "bounds": [min_b, max_b],
            },
            {
                "label": lbl_rev,
                "source_clip": f"{clip_mode}_rev",
                "path": to_ms_rel,
                "frames": n_ms,
                "frame_duration": 1.0 / 30.0,
                "bounds": [min_b, max_b],
            },
        ]
    doc = {
        "id": exhibit_id,
        "code": code,
        "surfaces": surfaces,
        "bounds": [min_b, max_b],
        "vertices": tv,
        "triangles": tt,
        "sha256": hashlib.sha256(bin_chunks).hexdigest(),
        "rigs": [{"names": bone_names, "rest": rest_t12}],
        "display_pose": [display_pose_t12],
        "mechanism_clips": clips_meta,
    }
    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    return doc


if __name__ == "__main__":
    toc = cpk_tool.read_toc(gbo2_convert.CPK_PATH)
    toc_idx = {(e["dir"], e["file"]): e for e in toc}
    out_dir = os.environ.get("GBO2_OUT_DIR", "output")
    tmp_dir = os.path.join(out_dir, "_tmp_dds")
    os.makedirs(tmp_dir, exist_ok=True)
    with open(gbo2_convert.CPK_PATH, "rb") as f:
        convert_transforming_ms(
            "zet_00", 5, os.path.join(out_dir, "zeta"),
            "ms_035", [("wg_zet_00", "RightWeapon"), ("sh_zet_00", "LeftShield")],
            toc_idx, f, tmp_dir,
        )
