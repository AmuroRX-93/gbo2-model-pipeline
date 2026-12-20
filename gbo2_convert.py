#!/usr/bin/env python3
"""Convert GBO2 Mobile Suits (unpacked R+A normals, G-channel AO, smooth normals, intact joints + default weapon) and standalone weapons into AC Museum godot-data format."""
import collections
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpk_tool

CPK_PATH = os.environ.get("GBO2_CPK_PATH", "game.cpk")
EMISSIVE_BIN = os.environ.get("GBO2_EMISSIVE_BIN", os.path.join("extracted_meta", "boot_param_unpacked", "unit_emissive.bin"))
_EMISSIVE_DB = None


def get_emissive_db() -> dict:
    """Return {(ms_code, emi_slot_int): (r, g, b, intensity)} from unit_emissive.bin."""
    global _EMISSIVE_DB
    if _EMISSIVE_DB is not None:
        return _EMISSIVE_DB
    db = {}
    if not os.path.exists(EMISSIVE_BIN):
        _EMISSIVE_DB = db
        return db
    with open(EMISSIVE_BIN, "rb") as f:
        d = f.read()
    num_tables, col_info_off, str_off, _, _, tables_off = struct.unpack_from("<6I", d, 8)
    for ti in range(num_tables):
        toff = tables_off + ti * 40
        tname = d[toff : toff + 16].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if tname != "UNIQUE":
            continue
        _, nr, rs, nc, cs, do = struct.unpack_from("<6I", d, toff + 16)
        cts = struct.unpack_from(f"<{nc}I", d, col_info_off + cs)
        offs, cur = [], 0
        for ct in cts:
            sz = 8 if ct in (25, 27) else 4
            offs.append((cur, ct, sz))
            cur += sz
        def rstr(off):
            if off == 0 or str_off + off >= len(d):
                return ""
            p = str_off + off
            return d[p : d.find(b"\x00", p)].decode("utf-8", errors="replace")
        for r in range(nr):
            ro = do + r * rs
            code = rstr(struct.unpack_from("<Q", d, ro + offs[0][0])[0])
            emi_id = struct.unpack_from("<i", d, ro + offs[1][0])[0]
            cr = struct.unpack_from("<f", d, ro + offs[4][0])[0]
            cg = struct.unpack_from("<f", d, ro + offs[5][0])[0]
            cb = struct.unpack_from("<f", d, ro + offs[6][0])[0]
            inten = struct.unpack_from("<f", d, ro + offs[10][0])[0]
            if code and (cr > 0.01 or cg > 0.01 or cb > 0.01):
                db[(code, emi_id)] = (cr, cg, cb, max(0.8, inten))
        break
    _EMISSIVE_DB = db
    return db


# ---------- Minimal 4x4 row-vector math (DirectX / BFMDLH convention) ----------

def mat4_identity():
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def mat4_mul(a, b):
    out = [0.0] * 16
    for r in range(4):
        r4 = r * 4
        a0, a1, a2, a3 = a[r4], a[r4 + 1], a[r4 + 2], a[r4 + 3]
        out[r4]     = a0 * b[0] + a1 * b[4] + a2 * b[8]  + a3 * b[12]
        out[r4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9]  + a3 * b[13]
        out[r4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10] + a3 * b[14]
        out[r4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3 * b[15]
    return out


def mat4_trs_deg(tx, ty, tz, rx_deg, ry_deg, rz_deg, sx=1.0, sy=1.0, sz=1.0):
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)
    mrx = [1, 0, 0, 0,  0, cx, sx_r, 0,  0, -sx_r, cx, 0,  0, 0, 0, 1]
    mry = [cy, 0, -sy_r, 0,  0, 1, 0, 0,  sy_r, 0, cy, 0,  0, 0, 0, 1]
    mrz = [cz, sz_r, 0, 0,  -sz_r, cz, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1]
    ms  = [sx, 0, 0, 0,  0, sy, 0, 0,  0, 0, sz, 0,  0, 0, 0, 1]
    m = mat4_mul(mat4_mul(mat4_mul(ms, mrx), mry), mrz)
    m[12], m[13], m[14] = tx, ty, tz
    return m


def vec3_mul_mat4(x, y, z, m):
    return (
        x * m[0] + y * m[4] + z * m[8]  + m[12],
        x * m[1] + y * m[5] + z * m[9]  + m[13],
        x * m[2] + y * m[6] + z * m[10] + m[14],
    )


# ---------- SORT bone names & BFANIMH pose parsing ----------

def read_sort_names(blob: bytes, sort_off: int) -> dict:
    if sort_off <= 0 or sort_off + 0x30 > len(blob) or blob[sort_off : sort_off + 4] != b"SORT":
        return {}
    cnt = struct.unpack_from("<I", blob, sort_off + 4)[0]
    names_off = sort_off + struct.unpack_from("<Q", blob, sort_off + 0x20)[0]
    idx_off = sort_off + struct.unpack_from("<Q", blob, sort_off + 0x28)[0]
    if idx_off + cnt * 8 > len(blob):
        return {}
    entries = [struct.unpack_from("<II", blob, idx_off + i * 8) for i in range(cnt)]
    out = {}
    for i, (rel, node_idx) in enumerate(entries):
        next_rel = entries[i + 1][0] if i + 1 < cnt else (idx_off - names_off)
        raw = blob[names_off + rel : names_off + next_rel]
        chunks = [raw[k : k + 8][::-1] for k in range(0, len(raw), 8)]
        s = b"".join(chunks).replace(b"\x00", b"").decode("utf-8", errors="replace")
        out[node_idx] = s
    return out


def parse_bfanim_static(anim_blob: bytes) -> dict:
    if not anim_blob or anim_blob[:7] != b"BFANIMH":
        return {}
    tracks_off = struct.unpack_from("<Q", anim_blob, 0x28)[0]
    bmap_off = struct.unpack_from("<Q", anim_blob, 0x38)[0]
    nb, nt = struct.unpack_from("<2I", anim_blob, 0x40)
    if nt == 0 or tracks_off + nt * 80 > len(anim_blob):
        return {}
    bmap = struct.unpack_from(f"<{nb}h", anim_blob, bmap_off)
    out = {}
    for bone_idx, tr_idx in enumerate(bmap):
        if 0 <= tr_idx < nt:
            to = tracks_off + tr_idx * 80
            rx, ry, rz, tx, ty, tz, sx, sy, sz = struct.unpack_from("<9f", anim_blob, to + 8)
            out[bone_idx] = (tx, ty, tz, rx, ry, rz, sx, sy, sz)
    return out


def load_pose_from_fpk(cpk_file, anim_fpk_entry: dict, prefer_armed: bool = False) -> dict:
    if not anim_fpk_entry:
        return {}
    fpk = cpk_tool.extract_entry(cpk_file, anim_fpk_entry)
    if fpk[:4] != b"FPK\x00":
        return {}
    _, cnt, tbl_off, data_off = struct.unpack_from("<4sIII", fpk, 0)
    blobs = {}
    want = {
        "a0_pose_fa0_ln_anim.bin", "a0_pose_fa0_un_anim.bin",
        "a0_base_fa0_ln_anim.bin", "a0_base_fa0_un_anim.bin",
    }
    skel_blob = None
    for i in range(cnt):
        raw = fpk[tbl_off + i * 80 : tbl_off + (i + 1) * 80]
        name = raw[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        off, sz, _, _ = struct.unpack_from("<4I", raw, 64)
        if name in want:
            blobs[name] = fpk[data_off + off : data_off + off + sz]
        elif name.endswith("_skel.bin"):
            skel_blob = fpk[data_off + off : data_off + off + sz]
    if not skel_blob:
        return {}
    sk_sort_off = struct.unpack_from("<Q", skel_blob, 0x30)[0]
    sk_names = read_sort_names(skel_blob, sk_sort_off)
    tracks = {}
    if prefer_armed:
        ln = blobs.get("a0_base_fa0_ln_anim.bin") or blobs.get("a0_pose_fa0_ln_anim.bin")
        un = blobs.get("a0_base_fa0_un_anim.bin") or blobs.get("a0_pose_fa0_un_anim.bin")
    else:
        ln = blobs.get("a0_pose_fa0_ln_anim.bin") or blobs.get("a0_base_fa0_ln_anim.bin")
        un = blobs.get("a0_pose_fa0_un_anim.bin") or blobs.get("a0_base_fa0_un_anim.bin")
    if ln:
        tracks.update(parse_bfanim_static(ln))
    if un:
        tracks.update(parse_bfanim_static(un))
    return {sk_names[bi]: trs for bi, trs in tracks.items() if bi in sk_names}


# Safe upper/lower humanoid bones whose pure rotations produce a natural hangar standing pose
# WITHOUT twisting backpack propellant tanks, skirt flaps, or non-humanoid appendages.
SAFE_POSE_ROT_BONES = {
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftWeapon", "LeftShield",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightWeapon",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
}


def load_weapon_mont_pose(cpk_file, anim_fpk_entry: dict) -> dict:
    """Load native GBO2 stowed-weapon pose (w0_mont_fa0_un_anim.bin / w0_mont_fa0_ul_anim.bin)
    from weapon/ms/{w_code}/{w_code}_anim.fpk so retractable stowed weapons (e.g. GM III CC beam javelin)
    fold cleanly into their stowed state."""
    if not anim_fpk_entry:
        return {}
    fpk = cpk_tool.extract_entry(cpk_file, anim_fpk_entry)
    if fpk[:4] != b"FPK\x00":
        return {}
    _, cnt, tbl_off, data_off = struct.unpack_from("<4sIII", fpk, 0)
    blobs = {}
    skel_blob = None
    want = {"w0_mont_fa0_un_anim.bin", "w0_mont_fa0_ul_anim.bin"}
    for i in range(cnt):
        raw = fpk[tbl_off + i * 80 : tbl_off + (i + 1) * 80]
        name = raw[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        off, sz, _, _ = struct.unpack_from("<4I", raw, 64)
        if name in want:
            blobs[name] = fpk[data_off + off : data_off + off + sz]
        elif name.endswith("_skel.bin"):
            skel_blob = fpk[data_off + off : data_off + off + sz]
    if not blobs or not skel_blob:
        return {}
    sk_sort_off = struct.unpack_from("<Q", skel_blob, 0x30)[0]
    sk_names = read_sort_names(skel_blob, sk_sort_off)
    pose_by_name = {}
    for key in ("w0_mont_fa0_ul_anim.bin", "w0_mont_fa0_un_anim.bin"):
        if key in blobs:
            for bi, trs in parse_bfanim_static(blobs[key]).items():
                bn = sk_names.get(bi)
                if bn:
                    pose_by_name[bn] = trs
    return pose_by_name


def compute_posed_skeleton(mdl: bytes, pose_by_name: dict, full_trs: bool = False):
    """Return (skin_mats, world_mats, name_to_node_idx).
    For MS bodies (full_trs=False), preserves each MS's BFMDLNODE bind translations so joints never dislocate.
    For a weapon's own stowed clip (full_trs=True, w0_mont_fa0), applies full native T/R/S."""
    node_off = struct.unpack_from("<Q", mdl, 0x30)[0]
    node_cnt = struct.unpack_from("<I", mdl, 0xA0)[0]
    parent_tbl_off = struct.unpack_from("<Q", mdl, 0x80)[0]
    sort_off = struct.unpack_from("<Q", mdl, 0x90)[0]
    parents = struct.unpack_from(f"<{node_cnt}h", mdl, parent_tbl_off)
    idx_to_name = read_sort_names(mdl, sort_off)
    name_to_idx = {v: k for k, v in idx_to_name.items()}

    local_mats = []
    inv_bind_mats = []
    bind_world_mats = []
    for i in range(node_cnt):
        o = node_off + i * 0xD0
        sx, sy, sz = struct.unpack_from("<3f", mdl, o + 0x10)
        tx, ty, tz = struct.unpack_from("<3f", mdl, o + 0x20)
        rx, ry, rz = struct.unpack_from("<3f", mdl, o + 0x30)
        bind_w = list(struct.unpack_from("<16f", mdl, o + 0x50))
        inv_b = list(struct.unpack_from("<16f", mdl, o + 0x90))
        bind_world_mats.append(bind_w)
        inv_bind_mats.append(inv_b)
        bn = idx_to_name.get(i, "")
        if pose_by_name and bn and bn != "Root" and bn in pose_by_name:
            ptx, pty, ptz, prx, pry, prz, psx, psy, psz = pose_by_name[bn]
            if full_trs:
                local_mats.append(mat4_trs_deg(ptx, pty, ptz, prx, pry, prz, psx, psy, psz))
            elif bn == "LeftShield" and (abs(ptx) > 1e-4 or abs(pty) > 1e-4 or abs(ptz) > 1e-4):
                local_mats.append(mat4_trs_deg(ptx, pty, ptz, prx, pry, prz, sx, sy, sz))
            else:
                local_mats.append(mat4_trs_deg(tx, ty, tz, prx, pry, prz, sx, sy, sz))
        else:
            local_mats.append(mat4_trs_deg(tx, ty, tz, rx, ry, rz, sx, sy, sz))

    if not pose_by_name:
        return [mat4_identity() for _ in range(node_cnt)], bind_world_mats, name_to_idx

    world_mats = [None] * node_cnt
    def get_world(idx):
        if world_mats[idx] is not None:
            return world_mats[idx]
        p = parents[idx]
        if p < 0 or p >= node_cnt or p == idx:
            world_mats[idx] = local_mats[idx]
        else:
            world_mats[idx] = mat4_mul(local_mats[idx], get_world(p))
        return world_mats[idx]

    for i in range(node_cnt):
        get_world(i)

    skin_mats = [mat4_mul(inv_bind_mats[i], world_mats[i]) for i in range(node_cnt)]
    return skin_mats, world_mats, name_to_idx


# ---------- DDS / BFCC / Normal+AO Unpacking ----------

def dds_to_image(dds_bytes: bytes, tmp_dir: str, tag: str):
    if not dds_bytes or dds_bytes[:4] != b"DDS ":
        return None
    os.makedirs(tmp_dir, exist_ok=True)
    dds_path = os.path.join(tmp_dir, f"{tag}_{os.getpid()}.dds")
    png_path = os.path.join(tmp_dir, f"{tag}_{os.getpid()}.png")
    with open(dds_path, "wb") as f:
        f.write(dds_bytes)
    res = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", dds_path, png_path], capture_output=True)
    try:
        os.remove(dds_path)
    except OSError:
        pass
    if res.returncode != 0 or not os.path.exists(png_path):
        return None
    im = Image.open(png_path).convert("RGBA")
    im.load()
    try:
        os.remove(png_path)
    except OSError:
        pass
    return im


def unpack_gbo2_normal_and_ao(dds_bytes: bytes, nrm_png_path: str, tmp_dir: str, tag: str):
    """GBO2 Tex.bin normal map packs: R=Nx, G=AO, B=255, A=Ny.
    Saves a standard OpenGL/Godot tangent-space normal map PNG and returns the G-channel AO numpy array (0..1)."""
    im = dds_to_image(dds_bytes, tmp_dir, tag)
    if im is None:
        return None
    a = np.array(im)
    # Verify if this is GBO2 packed normal (B channel mostly >= 250)
    is_packed = (a[:, :, 2].mean() > 245.0)
    if is_packed:
        nx = (a[:, :, 0].astype(np.float32) / 255.0) * 2.0 - 1.0
        ny = (a[:, :, 3].astype(np.float32) / 255.0) * 2.0 - 1.0
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        nrm = np.stack([
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
        ], axis=-1)
        os.makedirs(os.path.dirname(nrm_png_path), exist_ok=True)
        Image.fromarray(nrm, mode="RGB").save(nrm_png_path, optimize=False)
        ao = a[:, :, 1].astype(np.float32) / 255.0
        return ao
    else:
        os.makedirs(os.path.dirname(nrm_png_path), exist_ok=True)
        im.convert("RGB").save(nrm_png_path, optimize=False)
        return None


def save_albedo_with_ao(dds_bytes: bytes, ao_arr, out_png_path: str, tmp_dir: str, tag: str) -> bool:
    im = dds_to_image(dds_bytes, tmp_dir, tag)
    if im is None:
        return False
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    if ao_arr is not None:
        rgb = np.array(im.convert("RGB"), dtype=np.float32)
        if ao_arr.shape[:2] != rgb.shape[:2]:
            ao_im = Image.fromarray((ao_arr * 255.0).astype(np.uint8), mode="L").resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
            ao = np.array(ao_im, dtype=np.float32) / 255.0
        else:
            ao = ao_arr
        # Crisp panel-line & crevice AO (0.28..1.0) so face vents, panel seams, and rivets pop cleanly!
        factor = 0.28 + 0.72 * ao[:, :, None]
        rgb = np.clip(rgb * factor, 0, 255).astype(np.uint8)
        Image.fromarray(rgb, mode="RGB").save(out_png_path, optimize=False)
    else:
        im.convert("RGB").save(out_png_path, optimize=False)
    return True


def extract_bfcc(cpk_file, bfcc_entry: dict):
    if not bfcc_entry:
        return {}, {}
    base = bfcc_entry["offset"]
    cpk_file.seek(base)
    hdr = cpk_file.read(16)
    if hdr[:4] != b"FPK\x00":
        return {}, {}
    _, cnt, tbl_off, data_off = struct.unpack("<4sIII", hdr)
    entries = []
    cpk_file.seek(base + tbl_off)
    for _ in range(cnt):
        raw = cpk_file.read(80)
        name = raw[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        off, sz, _, _ = struct.unpack_from("<4I", raw, 64)
        entries.append((name, off, sz))
    files, mat_map = {}, {}
    for name, off, sz in entries:
        if name.endswith(".bfccbin") or name.endswith("_col.DDS") or name.endswith("_gloss.DDS") or name.endswith("_chg_n2.DDS"):
            cpk_file.seek(base + data_off + off)
            data = cpk_file.read(sz)
            files[name] = data
            if name.endswith(".bfccbin") and len(data) >= 4:
                n_map = struct.unpack_from("<I", data, 0)[0]
                for i in range(n_map):
                    if 4 + i * 2 + 2 <= len(data):
                        mat_map[data[4 + i * 2]] = data[4 + i * 2 + 1]
    return mat_map, files


_UNIT_DEFCOL_CACHE = None


def load_unit_defcol_palette(cpk_file, toc_index: dict, ms_code: str):
    """Load 16-slot native RGBA8 paint palette for ms_code from color_change/palt/unit/unit_defcol.fpk."""
    global _UNIT_DEFCOL_CACHE
    if _UNIT_DEFCOL_CACHE is None:
        _UNIT_DEFCOL_CACHE = {}
        e = toc_index.get(("color_change/palt/unit", "unit_defcol.fpk"))
        if e:
            base = e["offset"]
            cpk_file.seek(base)
            hdr = cpk_file.read(16)
            if hdr[:4] == b"FPK\x00":
                _, cnt, tbl_off, data_off = struct.unpack("<4sIII", hdr)
                cpk_file.seek(base + tbl_off)
                items = []
                for _ in range(cnt):
                    raw = cpk_file.read(80)
                    nm = raw[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    eoff, esz, _, _ = struct.unpack_from("<4I", raw, 64)
                    if nm.endswith("_palt.bin") and esz >= 64:
                        items.append((nm[:-9], eoff, esz))
                for mcode, eoff, esz in items:
                    cpk_file.seek(base + data_off + eoff)
                    b = cpk_file.read(64)
                    _UNIT_DEFCOL_CACHE[mcode] = [tuple(b[i * 4 : i * 4 + 4]) for i in range(16)]
    return _UNIT_DEFCOL_CACHE.get(ms_code)


def save_recolored_albedo_with_ao(
    col_dds: bytes,
    chg_dds: bytes,
    parent_palt: list,
    ao_arr,
    out_png_path: str,
    tmp_dir: str,
    tag: str,
) -> bool:
    """Apply parent MS's unit_defcol.fpk palette to a reused weapon's _col.DDS via _chg_n2.DDS alpha slots."""
    im_col = dds_to_image(col_dds, tmp_dir, f"{tag}_rc_col")
    im_chg = dds_to_image(chg_dds, tmp_dir, f"{tag}_rc_chg")
    if im_col is None:
        return False
    rgb = np.array(im_col.convert("RGB"), dtype=np.float32)
    if im_chg is not None and parent_palt:
        if im_chg.size != im_col.size:
            im_chg = im_chg.resize(im_col.size, Image.Resampling.NEAREST)
        a = np.array(im_chg.convert("RGBA"))[:, :, 3]
        slots = a // 16
        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        for s_idx in range(1, 16):
            pr, pg, pb, _ = parent_palt[s_idx]
            if pr == 0 and pg == 0 and pb == 0:
                continue
            mask = (slots == s_idx)
            if not np.any(mask):
                continue
            med_l = float(np.median(luma[mask]))
            if med_l > 5.0:
                shade = np.clip(luma[mask] / med_l, 0.65, 1.35)
            else:
                shade = 1.0
            rgb[mask, 0] = np.clip(pr * shade, 0, 255)
            rgb[mask, 1] = np.clip(pg * shade, 0, 255)
            rgb[mask, 2] = np.clip(pb * shade, 0, 255)
    if ao_arr is not None:
        h, w = rgb.shape[:2]
        if ao_arr.shape != (h, w):
            ao_im = Image.fromarray((ao_arr * 255.0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
            ao = np.array(ao_im, dtype=np.float32) / 255.0
        else:
            ao = ao_arr
        factor = 0.28 + 0.72 * ao
        rgb = np.clip(rgb * factor[:, :, None], 0, 255)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(out_png_path, optimize=False)
    return True


def unpack_gbo2_gloss_pbr(dds_bytes: bytes, metal_png: str, rough_png: str, tmp_dir: str, tag: str):
    """Unpack GBO2 _gloss.DDS (R=specular/metal, B=paint-dielectric mask) into Godot metallic_texture & roughness_texture."""
    im = dds_to_image(dds_bytes, tmp_dir, tag)
    if im is None:
        return False
    a = np.array(im, dtype=np.float32)
    r = a[:, :, 0]
    b = a[:, :, 2]
    # Painted armor has R ~= B (~80) -> low metallic (~0.10), satin roughness (~0.52)
    # Bare metal frame/backpack/nozzles has high R (~140), low B (~10) -> high metallic (~0.80), sleek roughness (~0.32)
    metal = np.clip((r - b) / 130.0 * 0.85 + 0.08, 0.05, 0.90)
    rough = np.clip(0.74 - (r / 255.0) * 0.52, 0.24, 0.85)
    os.makedirs(os.path.dirname(metal_png), exist_ok=True)
    Image.fromarray((metal * 255.0).astype(np.uint8), mode="L").save(metal_png, optimize=False)
    Image.fromarray((rough * 255.0).astype(np.uint8), mode="L").save(rough_png, optimize=False)
    return True


def compute_smooth_normals(positions, raw_indices, crease_cos=0.55):
    """Compute outward-facing smooth normals (welding coincident vertices within 56 deg crease angle).
    Matches Godot's (i0, i2, i1) front-face winding."""
    n = len(positions)
    # 1. Per-vertex face normal accumulation (using outward cross product for (i0, i1, i2))
    fnx, fny, fnz = [0.0] * n, [0.0] * n, [0.0] * n
    for t in range(0, len(raw_indices), 3):
        i0, i1, i2 = raw_indices[t], raw_indices[t + 1], raw_indices[t + 2]
        if i0 >= n or i1 >= n or i2 >= n:
            continue
        p0, p1, p2 = positions[i0], positions[i1], positions[i2]
        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        fnx[i0] += cx; fny[i0] += cy; fnz[i0] += cz
        fnx[i1] += cx; fny[i1] += cy; fnz[i1] += cz
        fnx[i2] += cx; fny[i2] += cy; fnz[i2] += cz

    # Normalize initial per-vertex normals
    vnorm = []
    for i in range(n):
        ln = math.sqrt(fnx[i] * fnx[i] + fny[i] * fny[i] + fnz[i] * fnz[i])
        vnorm.append((fnx[i] / ln, fny[i] / ln, fnz[i] / ln) if ln > 1e-8 else (0.0, 1.0, 0.0))

    # 2. Weld coincident vertices (quantized to 0.5 mm) if angle <= ~56 deg -> silky smooth Zeon curves!
    buckets = collections.defaultdict(list)
    for i, (px, py, pz) in enumerate(positions):
        buckets[(round(px * 2000), round(py * 2000), round(pz * 2000))].append(i)

    out = list(vnorm)
    for idxs in buckets.values():
        if len(idxs) <= 1:
            continue
        for i in idxs:
            nx0, ny0, nz0 = vnorm[i]
            sx, sy, sz = nx0, ny0, nz0
            for j in idxs:
                if j == i:
                    continue
                nx1, ny1, nz1 = vnorm[j]
                if nx0 * nx1 + ny0 * ny1 + nz0 * nz1 >= crease_cos:
                    sx += nx1; sy += ny1; sz += nz1
            ln = math.sqrt(sx * sx + sy * sy + sz * sz)
            if ln > 1e-8:
                out[i] = (sx / ln, sy / ln, sz / ln)
    return out


def _vnorm(v):
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / ln, v[1] / ln, v[2] / ln) if ln > 1e-8 else (0.0, 0.0, 1.0)


def _vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _measure_ik_bind_length(wmdl: bytes) -> float:
    """Measure the exact native rest arc length of an ik_* cable from its BFMDLH Joint* bind skeleton."""
    try:
        _, world_mats, name_to_idx = compute_posed_skeleton(wmdl, {})
        # Collect ordered joint positions (Joint1..N or joint00..N)
        joints = []
        for bn, bi in name_to_idx.items():
            m = re.match(r"^joint(\d+)$", bn.lower())
            if m:
                joints.append((int(m.group(1)), (world_mats[bi][12], world_mats[bi][13], world_mats[bi][14])))
        if len(joints) >= 2:
            joints.sort()
            total = 0.0
            for i in range(len(joints) - 1):
                a, b = joints[i][1], joints[i + 1][1]
                total += math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)
            return total
    except Exception:
        pass
    return 0.0


def _hermite_arc_length(p0, p1, z0, z1, s: float, n: int = 24) -> float:
    t0 = (z0[0] * s, z0[1] * s, z0[2] * s)
    t1 = (z1[0] * s, z1[1] * s, z1[2] * s)
    prev = p0
    total = 0.0
    for i in range(1, n + 1):
        u = i / float(n)
        u2 = u * u
        u3 = u2 * u
        h00 = 2 * u3 - 3 * u2 + 1
        h10 = u3 - 2 * u2 + u
        h01 = -2 * u3 + 3 * u2
        h11 = u3 - u2
        cur = (
            h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0],
            h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1],
            h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2],
        )
        total += math.sqrt((cur[0] - prev[0]) ** 2 + (cur[1] - prev[1]) ** 2 + (cur[2] - prev[2]) ** 2)
        prev = cur
    return total


def _build_ik_spline_frames(m_start, m_end, steps: int = 64, bind_len: float = 0.0):
    """Build parallel-transported Bishop frames along a cubic Hermite cable from m_start to m_end.

    Tangent magnitude s is solved directly from the cable's native Mdl.bin rest arc length bind_len
    (10-step bisection so the Hermite curve matches the original bone-chain length without guessing).
    """
    p0 = (m_start[12], m_start[13], m_start[14])
    p1 = (m_end[12], m_end[13], m_end[14])
    chord = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    dist = math.sqrt(_vdot(chord, chord))
    if dist < 1e-4:
        return None
    chord_n = (chord[0] / dist, chord[1] / dist, chord[2] / dist)
    z0 = _vnorm((m_start[8], m_start[9], m_start[10]))
    z1 = _vnorm((m_end[8], m_end[9], m_end[10]))
    if _vdot(z1, chord_n) < -0.35:
        z1 = (-z1[0], -z1[1], -z1[2])
    if bind_len > dist * 1.01:
        lo, hi = dist * 0.2, dist * 2.2
        target_len = min(bind_len, dist * 1.65)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if _hermite_arc_length(p0, p1, z0, z1, mid) < target_len:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)
    else:
        s = dist * 0.25
    t0 = (z0[0] * s, z0[1] * s, z0[2] * s)
    t1 = (z1[0] * s, z1[1] * s, z1[2] * s)

    pts = []
    tans = []
    for i in range(steps + 1):
        u = i / float(steps)
        u2 = u * u
        u3 = u2 * u
        h00 = 2 * u3 - 3 * u2 + 1
        h10 = u3 - 2 * u2 + u
        h01 = -2 * u3 + 3 * u2
        h11 = u3 - u2
        px = h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0]
        py = h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1]
        pz = h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2]
        dh00 = 6 * u2 - 6 * u
        dh10 = 3 * u2 - 4 * u + 1
        dh01 = -6 * u2 + 6 * u
        dh11 = 3 * u2 - 2 * u
        tx = dh00 * p0[0] + dh10 * t0[0] + dh01 * p1[0] + dh11 * t1[0]
        ty = dh00 * p0[1] + dh10 * t0[1] + dh01 * p1[1] + dh11 * t1[1]
        tz = dh00 * p0[2] + dh10 * t0[2] + dh01 * p1[2] + dh11 * t1[2]
        pts.append((px, py, pz))
        tans.append(_vnorm((tx, ty, tz)))

    # Initial orthonormal frame at u=0 aligned with m_start X/Y
    t_cur = tans[0]
    y_hint = _vnorm((m_start[4], m_start[5], m_start[6]))
    if abs(_vdot(y_hint, t_cur)) > 0.95:
        y_hint = _vnorm((m_start[0], m_start[1], m_start[2]))
    r_cur = _vnorm(_vcross(y_hint, t_cur))
    u_cur = _vnorm(_vcross(t_cur, r_cur))

    frames = [(pts[0], r_cur, u_cur, t_cur)]
    for i in range(1, steps + 1):
        t_next = tans[i]
        # Parallel transport r_cur onto plane perpendicular to t_next
        dot_rt = _vdot(r_cur, t_next)
        r_proj = (r_cur[0] - dot_rt * t_next[0], r_cur[1] - dot_rt * t_next[1], r_cur[2] - dot_rt * t_next[2])
        r_cur = _vnorm(r_proj)
        u_cur = _vnorm(_vcross(t_next, r_cur))
        frames.append((pts[i], r_cur, u_cur, t_next))
    return frames


def append_model_surfaces(
    code: str,
    mdl: bytes,
    vtx: bytes,
    tex: bytes,
    bfcc_entry,
    skin_mats,
    attach_mat,
    game_dir: str,
    cpk_file,
    tmp_dir: str,
    bin_chunks: bytearray,
    surfaces: list,
    min_b: list,
    max_b: list,
    is_weapon: bool = False,
    hide_commander_antenna: bool = False,
    ik_spline=None,
    parent_code: str = "",
    parent_palt=None,
):
    if mdl[:6] != b"BFMDLH":
        return 0, 0
    node_off, mesh_off, sub_off = struct.unpack_from("<QQQ", mdl, 0x30)
    mat_off, tex_off = struct.unpack_from("<QQ", mdl, 0x70)
    bone_pal_off = struct.unpack_from("<Q", mdl, 0x88)[0]
    node_cnt, mesh_cnt, sub_cnt, mat_cnt = struct.unpack_from("<4I", mdl, 0xA0)
    lod_off = struct.unpack_from("<Q", mdl, 0x50)[0]
    _, lod_cnt, _, tex_cnt = struct.unpack_from("<4I", mdl, 0xB0)

    lod0_start, lod0_count = struct.unpack_from("<HH", mdl, lod_off + 16)
    if lod0_count == 0 or lod0_start + lod0_count > mesh_cnt:
        lod0_start, lod0_count = 0, min(3, mesh_cnt)

    lod0_subs = []
    sub_palette = {}
    sub_mesh_node = {}
    sub_is_canopy_glass = {}
    sub_is_psychoframe = {}
    mesh_bone_names = read_sort_names(mdl, struct.unpack_from("<Q", mdl, 0x90)[0])
    parent_tbl_off = struct.unpack_from("<Q", mdl, 0x80)[0]
    node_parents = struct.unpack_from(f"<{node_cnt}h", mdl, parent_tbl_off) if node_cnt > 0 else ()
    mesh_indices = list(range(lod0_start, lod0_start + lod0_count))
    for mi in range(mesh_cnt):
        if mi not in mesh_indices:
            mo = mesh_off + mi * 0x40
            m_node = struct.unpack_from("<H", mdl, mo + 0x12)[0]
            mn_str = mesh_bone_names.get(m_node, "").lower()
            if "canopy" in mn_str:
                mesh_indices.append(mi)
    is_shield_mdl = code.startswith("sh_")
    kept_shield_mesh = False
    for mi in mesh_indices:
        mo = mesh_off + mi * 0x40
        _, mesh_node, sub_start, sub_count, pal_cnt, pal_byte_off = struct.unpack_from("<6H", mdl, mo + 0x10)
        mn_str = mesh_bone_names.get(mesh_node, "")
        mn_low = mn_str.lower()
        p_idx = node_parents[mesh_node] if (0 <= mesh_node < len(node_parents)) else -1
        p_low = mesh_bone_names.get(p_idx, "").lower()
        if p_low.startswith("lo0_change_ma") or "dmmy" in mn_low or "break" in mn_low or (code == "ad_gtk_00" and mn_low == "obj_up02"):
            continue
        if hide_commander_antenna and mn_low == "obj_ba00":
            continue
        if code == "yjf_00" and (mn_str.endswith("_G") or mn_str.endswith("_S")):
            continue
        if is_shield_mdl:
            if any(k in mn_low for k in ("decal", "dc", "daca", "polysurface", "_b0", "_b1", "dmg", "dama")):
                continue
            if kept_shield_mesh:
                continue
            kept_shield_mesh = True
        is_canopy_g = ("canopy" in mn_low) and ("frame" not in mn_low)
        is_psycho = mn_str.startswith(("obj_EmiD", "obj_EmiY"))
        pal = struct.unpack_from(f"<{pal_cnt}H", mdl, bone_pal_off + pal_byte_off) if pal_cnt > 0 else ()
        for si in range(sub_start, min(sub_start + sub_count, sub_cnt)):
            lod0_subs.append(si)
            sub_palette[si] = pal
            sub_mesh_node[si] = mesh_node
            sub_is_canopy_glass[si] = is_canopy_g
            sub_is_psychoframe[si] = is_psycho

    tex_table = [struct.unpack_from("<4I", mdl, tex_off + ti * 16)[:2] for ti in range(tex_cnt)]
    mat_sort_off = struct.unpack_from("<Q", mdl, 0x98)[0]
    mat_names = read_sort_names(mdl, mat_sort_off)
    emi_db = get_emissive_db()
    mat_to_bfcc, bfcc_files = extract_bfcc(cpk_file, bfcc_entry)

    # Propagate BFCC mapping to sibling materials sharing the same slot[0] texture index (fixes Guntank right tread!)
    slot0_to_bfcc = {}
    for mi in range(mat_cnt):
        s0 = struct.unpack_from("<H", mdl, mat_off + mi * 0x210 + 0x10)[0]
        if mi in mat_to_bfcc and s0 < len(tex_table):
            slot0_to_bfcc[s0] = mat_to_bfcc[mi]
    for mi in range(mat_cnt):
        if mi not in mat_to_bfcc:
            s0 = struct.unpack_from("<H", mdl, mat_off + mi * 0x210 + 0x10)[0]
            if s0 in slot0_to_bfcc:
                mat_to_bfcc[mi] = slot0_to_bfcc[s0]

    paint_rel_dir = f"paint/{code}"
    paint_abs_dir = os.path.join(game_dir, "assets", paint_rel_dir)
    os.makedirs(paint_abs_dir, exist_ok=True)

    mat_textures = {}
    ao_cache = {}
    used_mats = sorted(set(mdl[sub_off + si * 0x90 + 0x3D] for si in lod0_subs))
    for mat_idx in used_mats:
        if mat_idx >= mat_cnt:
            continue
        mo = mat_off + mat_idx * 0x210
        slots = [struct.unpack_from("<H", mdl, mo + 0x10 + s * 0x20)[0] for s in range(8)]
        diff_rel, norm_rel, metal_rel, rough_rel = "", "", "", ""
        ao_arr = None

        # 1. Unpack slot 1 normal map (R=Nx, A=Ny) + extract G-channel AO!
        if slots[1] < len(tex_table):
            toff, tsz = tex_table[slots[1]]
            if tsz > 512:
                png_name = f"{code}_nrm_{slots[1]:02d}.png"
                png_abs = os.path.join(paint_abs_dir, png_name)
                if slots[1] in ao_cache:
                    ao_arr = ao_cache[slots[1]]
                    norm_rel = f"{paint_rel_dir}/{png_name}"
                else:
                    ao_arr = unpack_gbo2_normal_and_ao(tex[toff : toff + tsz], png_abs, tmp_dir, f"{code}_n{slots[1]}")
                    ao_cache[slots[1]] = ao_arr
                    if os.path.exists(png_abs):
                        norm_rel = f"{paint_rel_dir}/{png_name}"

        # 2. Albedo + PBR Metallic/Roughness from BFCC (_col.DDS + _gloss.DDS)
        # NEVER let an emi_id material (which has ao_arr=None) overwrite an AO-baked _col.png!
        mname_pre = mat_names.get(mat_idx, "")
        is_emi_mat = mname_pre.startswith("emi_id") and mname_pre[6:].isdigit()
        if mat_idx in mat_to_bfcc and not is_emi_mat:
            bi = mat_to_bfcc[mat_idx]
            col_name = f"{code}_{bi:02d}_col.DDS"
            chg_name = f"{code}_{bi:02d}_chg_n2.DDS"
            if col_name not in bfcc_files and bi == 0 and f"{code}_col.DDS" in bfcc_files:
                col_name = f"{code}_col.DDS"
                chg_name = f"{code}_chg_n2.DDS"
            if col_name in bfcc_files:
                use_parent_recolor = (
                    is_weapon
                    and parent_palt is not None
                    and parent_code
                    and (chg_name in bfcc_files)
                    and len(code.split("_")) >= 2
                    and code.split("_")[1] != parent_code.split("_")[0]
                )
                if use_parent_recolor:
                    rc_rel_dir = f"paint/{parent_code}"
                    rc_abs_dir = os.path.join(game_dir, "assets", rc_rel_dir)
                    os.makedirs(rc_abs_dir, exist_ok=True)
                    png_name = f"{code}_bfcc_{bi:02d}_col.png"
                    png_abs = os.path.join(rc_abs_dir, png_name)
                    if save_recolored_albedo_with_ao(
                        bfcc_files[col_name], bfcc_files[chg_name], parent_palt, ao_arr,
                        png_abs, tmp_dir, f"{parent_code}_{code}_b{bi}"
                    ):
                        diff_rel = f"{rc_rel_dir}/{png_name}"
                else:
                    png_name = f"{code}_bfcc_{bi:02d}_col.png"
                    png_abs = os.path.join(paint_abs_dir, png_name)
                    if ao_arr is not None or not os.path.exists(png_abs):
                        if save_albedo_with_ao(bfcc_files[col_name], ao_arr, png_abs, tmp_dir, f"{code}_b{bi}"):
                            diff_rel = f"{paint_rel_dir}/{png_name}"
                    else:
                        diff_rel = f"{paint_rel_dir}/{png_name}"
            gloss_name = f"{code}_{bi:02d}_gloss.DDS"
            if gloss_name not in bfcc_files and bi == 0 and f"{code}_gloss.DDS" in bfcc_files:
                gloss_name = f"{code}_gloss.DDS"
            if gloss_name in bfcc_files:
                m_name = f"{code}_bfcc_{bi:02d}_metal.png"
                r_name = f"{code}_bfcc_{bi:02d}_rough.png"
                m_abs = os.path.join(paint_abs_dir, m_name)
                r_abs = os.path.join(paint_abs_dir, r_name)
                if unpack_gbo2_gloss_pbr(bfcc_files[gloss_name], m_abs, r_abs, tmp_dir, f"{code}_g{bi}"):
                    metal_rel = f"{paint_rel_dir}/{m_name}"
                    rough_rel = f"{paint_rel_dir}/{r_name}"

        # 3. Fallback albedo from slot 0 if > 8x8
        if not diff_rel and slots[0] < len(tex_table):
            toff, tsz = tex_table[slots[0]]
            if tsz > 512:
                png_name = f"{code}_tex_{slots[0]:02d}.png"
                png_abs = os.path.join(paint_abs_dir, png_name)
                if save_albedo_with_ao(tex[toff : toff + tsz], ao_arr, png_abs, tmp_dir, f"{code}_t{slots[0]}"):
                    diff_rel = f"{paint_rel_dir}/{png_name}"

        # Check official emissive material name (e.g. emi_id01 -> slot 0, emi_id02 -> slot 1, emi_id11 -> slot 10)
        mname = mat_names.get(mat_idx, "")
        emi_info = None
        if mname.startswith("emi_id") and mname[6:].isdigit():
            slot_num = int(mname[6:]) - 1
            emi_info = emi_db.get((code, slot_num))
            if emi_info is None and slot_num == 0:
                emi_info = emi_db.get((code, 0))
            if emi_info is not None:
                w_name = "_shared_emissive_white.png"
                w_abs = os.path.join(paint_abs_dir, w_name)
                if not os.path.exists(w_abs):
                    Image.new("RGB", (8, 8), (255, 255, 255)).save(w_abs)
                if not diff_rel:
                    diff_rel = f"{paint_rel_dir}/{w_name}"

        # Native BFMDLMAT transparent visor/glass check (never turn opaque weapons/armor into glass!)
        mname_low = mname.lower()
        is_glass = (
            (not diff_rel)
            and (not emi_info)
            and bool(norm_rel)
            and any(k in mname_low for k in ("visor", "glass", "clear", "canopy"))
        )
        if is_glass:
            glass_name = "_shared_visor_glass.png"
            glass_abs = os.path.join(paint_abs_dir, glass_name)
            if not os.path.exists(glass_abs):
                Image.new("RGBA", (16, 16), (255, 255, 255, 255)).save(glass_abs)
            diff_rel = f"{paint_rel_dir}/{glass_name}"

        # Skip only tiny 8x8 decal placeholders with no diffuse, no normal, and no emissive
        is_decal = (not diff_rel) and (not emi_info) and (slots[0] == 65535 or (not norm_rel and slots[0] < len(tex_table) and tex_table[slots[0]][1] <= 512))
        mat_textures[mat_idx] = {
            "diffuse": diff_rel, "normal": norm_rel,
            "metallic_texture": metal_rel, "roughness_texture": rough_rel,
            "is_glass": is_glass,
            "emissive": emi_info,
            "emissive_tex": f"{paint_rel_dir}/_shared_emissive_white.png" if emi_info else "",
            "skip": is_decal,
        }

    add_verts, add_tris = 0, 0
    for si in lod0_subs:
        so = sub_off + si * 0x90
        stride = mdl[so + 0x3C]
        mat_idx = mdl[so + 0x3D]
        m_info = mat_textures.get(mat_idx, {"diffuse": "", "normal": "", "skip": True})
        if m_info["skip"]:
            continue

        idx_off, vtx_off = struct.unpack_from("<II", mdl, so + 0x40)
        attrs = struct.unpack_from("<8I", mdl, so + 0x50)
        tri_cnt, vtx_cnt = struct.unpack_from("<II", mdl, so + 0x80)
        if tri_cnt == 0 or vtx_cnt == 0:
            continue

        uv_rel = attrs[1] - vtx_off
        if uv_rel < 12 or uv_rel + 4 > stride:
            uv_rel = 12
        idx_cnt = tri_cnt * 3
        sub_flags = struct.unpack_from("<I", mdl, so + 0x10)[0]
        is_u32_idx = bool(sub_flags & 0x10000) or (vtx_cnt > 65535)
        idx_stride = 4 if is_u32_idx else 2
        if idx_off + idx_cnt * idx_stride > len(vtx) or vtx_off + vtx_cnt * stride > len(vtx):
            continue

        raw_indices = struct.unpack_from(f"<{idx_cnt}{'I' if is_u32_idx else 'H'}", vtx, idx_off)
        pal = sub_palette.get(si, ())
        has_skin32 = (skin_mats is not None) and (stride == 32) and len(pal) > 0
        has_skin28 = (skin_mats is not None) and (stride == 28) and len(pal) > 0
        sub_bones28 = struct.unpack_from("<4H", mdl, so + 0x48) if has_skin28 else ()
        rigid_mat = None
        if (skin_mats is not None) and not has_skin32 and not has_skin28:
            # stride == 24 rigid submeshes store their exact single parent bone index (into pal) at so + 0x48!
            b0 = struct.unpack_from("<H", mdl, so + 0x48)[0]
            if len(pal) > 0 and b0 < len(pal):
                ni = pal[b0]
                if ni < len(skin_mats):
                    rigid_mat = skin_mats[ni]
            else:
                mn = sub_mesh_node.get(si, 0)
                if mn < len(skin_mats):
                    rigid_mat = skin_mats[mn]

        if is_weapon and attach_mat is not None:
            # Skip extended combat wire/anchor/grapple cables (> 25m local span) when attached to an MS
            wmin = [1e9, 1e9, 1e9]; wmax = [-1e9, -1e9, -1e9]
            for vi in range(0, vtx_cnt, max(1, vtx_cnt // 64)):
                px0, py0, pz0 = struct.unpack_from("<3f", vtx, vtx_off + vi * stride)
                if px0 < wmin[0]: wmin[0] = px0
                if py0 < wmin[1]: wmin[1] = py0
                if pz0 < wmin[2]: wmin[2] = pz0
                if px0 > wmax[0]: wmax[0] = px0
                if py0 > wmax[1]: wmax[1] = py0
                if pz0 > wmax[2]: wmax[2] = pz0
            if max(wmax[0] - wmin[0], wmax[1] - wmin[1], wmax[2] - wmin[2]) > 25.0:
                continue

        ik_z0, ik_z1, ik_rev = 0.0, 1.0, False
        if ik_spline is not None:
            z_lo, z_hi = 1e9, -1e9
            for vi in range(vtx_cnt):
                pz0 = struct.unpack_from("<f", vtx, vtx_off + vi * stride + 8)[0]
                if pz0 < z_lo: z_lo = pz0
                if pz0 > z_hi: z_hi = pz0
            if z_hi - z_lo > 1e-4:
                ik_z0, ik_z1 = z_lo, z_hi
                ik_rev = abs(z_lo) > abs(z_hi)

        positions, uvs = [], []
        for vi in range(vtx_cnt):
            vo = vtx_off + vi * stride
            px, py, pz = struct.unpack_from("<3f", vtx, vo)
            if ik_spline is not None:
                span = max(ik_z1 - ik_z0, 1e-4)
                u = (ik_z1 - pz) / span if ik_rev else (pz - ik_z0) / span
                if u < 0.0: u = 0.0
                elif u > 1.0: u = 1.0
                f_idx = u * (len(ik_spline) - 1)
                i0 = int(f_idx)
                i1 = min(i0 + 1, len(ik_spline) - 1)
                frac = f_idx - i0
                c0, r0, u0, _ = ik_spline[i0]
                c1, r1, u1, _ = ik_spline[i1]
                cx = c0[0] + (c1[0] - c0[0]) * frac
                cy = c0[1] + (c1[1] - c0[1]) * frac
                cz = c0[2] + (c1[2] - c0[2]) * frac
                rx = r0[0] + (r1[0] - r0[0]) * frac
                ry = r0[1] + (r1[1] - r0[1]) * frac
                rz = r0[2] + (r1[2] - r0[2]) * frac
                ux = u0[0] + (u1[0] - u0[0]) * frac
                uy = u0[1] + (u1[1] - u0[1]) * frac
                uz = u0[2] + (u1[2] - u0[2]) * frac
                px, py, pz = (
                    cx + px * rx + py * ux,
                    cy + px * ry + py * uy,
                    cz + px * rz + py * uz,
                )
            elif has_skin32:
                bi0, bi1, bi2, bi3 = vtx[vo + 12], vtx[vo + 13], vtx[vo + 14], vtx[vo + 15]
                bw0, bw1, bw2, bw3 = vtx[vo + 16], vtx[vo + 17], vtx[vo + 18], vtx[vo + 19]
                wsum = bw0 + bw1 + bw2 + bw3
                if wsum > 0:
                    sx_p = sy_p = sz_p = 0.0
                    for bi, bw in ((bi0, bw0), (bi1, bw1), (bi2, bw2), (bi3, bw3)):
                        if bw == 0:
                            continue
                        ni = pal[bi] if bi < len(pal) else 0
                        m = skin_mats[ni] if ni < len(skin_mats) else mat4_identity()
                        tx_p, ty_p, tz_p = vec3_mul_mat4(px, py, pz, m)
                        wf = bw / float(wsum)
                        sx_p += tx_p * wf; sy_p += ty_p * wf; sz_p += tz_p * wf
                    px, py, pz = sx_p, sy_p, sz_p
            elif has_skin28:
                bw0, bw1, bw2, bw3 = vtx[vo + 12], vtx[vo + 13], vtx[vo + 14], vtx[vo + 15]
                wsum = bw0 + bw1 + bw2 + bw3
                if wsum > 0:
                    sx_p = sy_p = sz_p = 0.0
                    for k, bw in enumerate((bw0, bw1, bw2, bw3)):
                        if bw == 0:
                            continue
                        pidx = sub_bones28[k]
                        ni = pal[pidx] if pidx < len(pal) else 0
                        m = skin_mats[ni] if ni < len(skin_mats) else mat4_identity()
                        tx_p, ty_p, tz_p = vec3_mul_mat4(px, py, pz, m)
                        wf = bw / float(wsum)
                        sx_p += tx_p * wf; sy_p += ty_p * wf; sz_p += tz_p * wf
                    px, py, pz = sx_p, sy_p, sz_p
            elif rigid_mat is not None:
                px, py, pz = vec3_mul_mat4(px, py, pz, rigid_mat)
            if attach_mat is not None and ik_spline is None:
                px, py, pz = vec3_mul_mat4(px, py, pz, attach_mat)
            # Rotate 180 deg around Y so MS faces +Z (museum camera)
            px, pz = -px, -pz
            positions.append((px, py, pz))
            if px < min_b[0]: min_b[0] = px
            if py < min_b[1]: min_b[1] = py
            if pz < min_b[2]: min_b[2] = pz
            if px > max_b[0]: max_b[0] = px
            if py > max_b[1]: max_b[1] = py
            if pz > max_b[2]: max_b[2] = pz
            u, vc = struct.unpack_from("<2e", vtx, vo + uv_rel)
            if math.isnan(u) or math.isinf(u): u = 0.0
            if math.isnan(vc) or math.isinf(vc): vc = 0.0
            uvs.append((u, vc))

        normals = compute_smooth_normals(positions, raw_indices)
        surf_off = len(bin_chunks)
        for px, py, pz in positions:
            bin_chunks += struct.pack("<3f", px, py, pz)
        for nx, ny, nz in normals:
            bin_chunks += struct.pack("<3f", nx, ny, nz)
        for u, vc in uvs:
            bin_chunks += struct.pack("<2f", u, vc)
        for u, vc in uvs:
            bin_chunks += struct.pack("<2f", u, vc)
        for t in range(0, idx_cnt, 3):
            bin_chunks += struct.pack("<3i", raw_indices[t], raw_indices[t + 2], raw_indices[t + 1])

        is_surf_glass = bool(m_info.get("is_glass", False)) or sub_is_canopy_glass.get(si, False)
        diff_use = m_info["diffuse"]
        if is_surf_glass:
            glass_name = "_shared_visor_glass.png"
            glass_abs = os.path.join(paint_abs_dir, glass_name)
            if not os.path.exists(glass_abs):
                Image.new("RGBA", (16, 16), (255, 255, 255, 255)).save(glass_abs)
            diff_use = f"{paint_rel_dir}/{glass_name}"
        s_doc = {
            "name": f"{code}_sub{si:02d}_m{mat_idx:02d}",
            "offset": surf_off,
            "vertices": vtx_cnt,
            "indices": idx_cnt,
            "diffuse": diff_use,
            "decal": "",
            "alpha": is_surf_glass,
        }
        if is_surf_glass:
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
        elif sub_is_psychoframe.get(si, False):
            # Official NT-D / Psychoframe glow for Unicorn / Banshee / Phenex family
            wa = os.path.join(paint_abs_dir, "_shared_emissive_white.png")
            if not os.path.exists(wa):
                Image.new("RGB", (8, 8), (255, 255, 255)).save(wa)
            if code.startswith("uga"):
                pc = [0.10, 1.00, 0.48]   # Awakened Emerald Green
            elif code.startswith(("ugp", "phx")):
                pc = [0.14, 0.65, 1.00]   # Perfectibility / Phenex Radiant Blue
            elif code.startswith(("bns", "bsn")):
                pc = [1.00, 0.56, 0.08]   # Banshee / Norn Burning Gold-Orange
            else:
                pc = [1.00, 0.12, 0.18]   # Unicorn / FA Crimson Red NT-D
            s_doc["emission"] = f"{paint_rel_dir}/_shared_emissive_white.png"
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
        add_verts += vtx_cnt
        add_tris += tri_cnt
    return add_verts, add_tris


def convert_ms(
    code: str,
    exhibit_id: int,
    game_dir: str,
    toc_index: dict,
    cpk_file,
    tmp_dir: str,
    anim_pack: str = "",
    attached_weapons: list = None,
    pose_cache: dict = None,
    hide_commander_antenna: bool = False,
):
    mdl_e = toc_index.get((f"unit/ms/{code}", f"{code}_Mdl.bin"))
    vtx_e = toc_index.get((f"unit/ms/{code}", f"{code}_Vtx.bin"))
    tex_e = toc_index.get((f"unit/ms/{code}", f"{code}_Tex.bin"))
    bfcc_e = toc_index.get(("color_change/bfcc/unit", f"{code}_bfcc.fpk"))
    if not (mdl_e and vtx_e and tex_e):
        return None

    mdl = cpk_tool.extract_entry(cpk_file, mdl_e)
    vtx = cpk_tool.extract_entry(cpk_file, vtx_e)
    tex = cpk_tool.extract_entry(cpk_file, tex_e)
    if mdl[:6] != b"BFMDLH":
        return None

    # Official GBO2 Hangar standing pose (a0_pose_fa0)
    pose_by_name = {}
    if anim_pack:
        if pose_cache is not None and anim_pack in pose_cache:
            pose_by_name = pose_cache[anim_pack]
        else:
            fpk_e = toc_index.get(("unit/ms/cmn_anim", f"{anim_pack}_anim.fpk"))
            pose_by_name = load_pose_from_fpk(cpk_file, fpk_e, prefer_armed=False)
            if pose_cache is not None:
                pose_cache[anim_pack] = pose_by_name

    skin_mats, world_mats, name_to_idx = compute_posed_skeleton(mdl, pose_by_name)

    bin_chunks = bytearray()
    surfaces = []
    min_b, max_b = [1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]
    total_verts, total_tris = append_model_surfaces(
        code, mdl, vtx, tex, bfcc_e, skin_mats, None,
        game_dir, cpk_file, tmp_dir, bin_chunks, surfaces, min_b, max_b,
        is_weapon=False, hide_commander_antenna=hide_commander_antenna,
    )

    if attached_weapons:
        # Build unified world-space socket dictionary (body bones + attached non-IK weapon bones)
        # so ik_* energy cables/pipes can deform smoothly from Start socket -> End socket!
        socket_world = {bn.lower(): world_mats[bi] for bn, bi in name_to_idx.items()}
        ordered_att = [a for a in attached_weapons if not str(a[0]).startswith("ik_")] + [
            a for a in attached_weapons if str(a[0]).startswith("ik_")
        ]
        for att in ordered_att:
            # Support both (w_code, bone_name) and (w_code, bone_name, tx, ty, tz, rx, ry, rz, scale) from MOUNTPOS!
            w_code, bone_name = att[0], att[1]
            if not w_code or not bone_name:
                continue
            b_idx = name_to_idx.get(bone_name)
            if b_idx is None:
                continue
            wm_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Mdl.bin"))
            wv_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Vtx.bin"))
            wt_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Tex.bin"))
            wb_e = toc_index.get(("color_change/bfcc/weapon", f"{w_code}_bfcc.fpk"))
            if not (wm_e and wv_e and wt_e):
                continue
            wmdl = cpk_tool.extract_entry(cpk_file, wm_e)
            wvtx = cpk_tool.extract_entry(cpk_file, wv_e)
            wtex = cpk_tool.extract_entry(cpk_file, wt_e)
            att_mat = world_mats[b_idx]
            if len(att) >= 9:
                tx, ty, tz, rx, ry, rz, sc = att[2], att[3], att[4], att[5], att[6], att[7], att[8]
                if sc <= 0.0:
                    sc = 1.0
                if abs(tx) > 1e-5 or abs(ty) > 1e-5 or abs(tz) > 1e-5 or abs(rx) > 1e-4 or abs(ry) > 1e-4 or abs(rz) > 1e-4 or abs(sc - 1.0) > 1e-4:
                    att_mat = mat4_mul(mat4_trs_deg(tx, ty, tz, rx, ry, rz, sc, sc, sc), att_mat)

            ik_spline = None
            if w_code.startswith("ik_"):
                bn_low = bone_name.lower()
                m_start = att_mat
                if "start" in bn_low:
                    end_key = re.sub(r"(?i)start", "end", bone_name).lower()
                else:
                    if "pipe_start" in socket_world:
                        m_start = socket_world["pipe_start"]
                    end_key = "pipe_end"
                m_end = socket_world.get(end_key)
                if m_end is not None:
                    ik_spline = _build_ik_spline_frames(m_start, m_end, bind_len=_measure_ik_bind_length(wmdl))
                else:
                    # Unattached dangling cable in unarmed hangar pose -> skip rather than sticking straight out
                    continue
            else:
                # Register weapon bones (e.g. Pipe_End_0/1 on wn_gst_00) into socket_world
                try:
                    _, w_wm, w_n2i = compute_posed_skeleton(wmdl, {})
                    for wbn, wbi in w_n2i.items():
                        wbl = wbn.lower()
                        if "pipe" in wbl or "end" in wbl:
                            socket_world[wbl] = mat4_mul(w_wm[wbi], att_mat)
                except Exception:
                    pass

            w_skin_mats = None
            if not w_code.startswith("ik_") and bone_name not in (
                "RightWeapon", "LeftWeapon", "LeftShield", "RightShield", "RightHand", "LeftHand",
            ):
                wa_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_anim.fpk"))
                if wa_e:
                    mont_pose = load_weapon_mont_pose(cpk_file, wa_e)
                    if mont_pose:
                        w_skin_mats, _, _ = compute_posed_skeleton(wmdl, mont_pose, full_trs=True)

            parent_palt = load_unit_defcol_palette(cpk_file, toc_index, code)
            av, at = append_model_surfaces(
                w_code, wmdl, wvtx, wtex, wb_e, w_skin_mats, att_mat,
                game_dir, cpk_file, tmp_dir, bin_chunks, surfaces, min_b, max_b,
                is_weapon=True, ik_spline=ik_spline, parent_code=code, parent_palt=parent_palt,
            )
            total_verts += av
            total_tris += at

    if not surfaces:
        return None

    gd_dir = os.path.join(game_dir, "godot-data")
    os.makedirs(gd_dir, exist_ok=True)
    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.bin"), "wb") as f:
        f.write(bin_chunks)
    doc = {
        "id": exhibit_id,
        "code": code,
        "surfaces": surfaces,
        "bounds": [min_b, max_b],
        "vertices": total_verts,
        "triangles": total_tris,
        "sha256": hashlib.sha256(bin_chunks).hexdigest(),
    }
    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    return doc


def convert_standalone_weapon(w_code: str, exhibit_id: int, game_dir: str, toc_index: dict, cpk_file, tmp_dir: str):
    wm_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Mdl.bin"))
    wv_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Vtx.bin"))
    wt_e = toc_index.get((f"weapon/ms/{w_code}", f"{w_code}_Tex.bin"))
    wb_e = toc_index.get(("color_change/bfcc/weapon", f"{w_code}_bfcc.fpk"))
    if not (wm_e and wv_e and wt_e):
        return None
    wmdl = cpk_tool.extract_entry(cpk_file, wm_e)
    wvtx = cpk_tool.extract_entry(cpk_file, wv_e)
    wtex = cpk_tool.extract_entry(cpk_file, wt_e)
    bin_chunks = bytearray()
    surfaces = []
    min_b, max_b = [1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]
    total_verts, total_tris = append_model_surfaces(
        w_code, wmdl, wvtx, wtex, wb_e, None, None,
        game_dir, cpk_file, tmp_dir, bin_chunks, surfaces, min_b, max_b, is_weapon=True,
    )
    if not surfaces:
        return None
    gd_dir = os.path.join(game_dir, "godot-data")
    os.makedirs(gd_dir, exist_ok=True)
    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.bin"), "wb") as f:
        f.write(bin_chunks)
    doc = {
        "id": exhibit_id,
        "code": w_code,
        "surfaces": surfaces,
        "bounds": [min_b, max_b],
        "vertices": total_verts,
        "triangles": total_tris,
        "sha256": hashlib.sha256(bin_chunks).hexdigest(),
    }
    with open(os.path.join(gd_dir, f"{exhibit_id:02d}.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    return doc
