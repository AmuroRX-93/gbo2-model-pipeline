#!/usr/bin/env python3
"""Parallel batch builder for GBO2 Museum: converts all 608 MS (posed + default weapon) and standalone weapons across 33 Gundam works."""
import collections
import json
import multiprocessing as mp
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpk_tool
import gbo2_convert
import gbo2_transform
from gbo2_works import WORKS, SID_TO_WORK

CPK_PATH = os.environ.get("GBO2_CPK_PATH", "game.cpk")
META_DIR = os.environ.get("GBO2_META_DIR", "extracted_meta")
MUSEUM_ROOT = os.environ.get("GBO2_OUT_DIR", "output")

FACTION_NAMES = {
    0: "中立 / 其他",
    1: "地球联邦军",
    2: "吉翁公国军",
    3: "奥古 / 卡拉巴",
    4: "提坦斯",
    5: "新吉翁 / 阿克西斯",
    6: "带袖的 / 残党",
    7: "其他势力",
}

WEAPON_PREFIX_CAT = {
    "wg": "光束步枪 / 主射击",
    "we": "实弹机枪 / 主射击",
    "wj": "火箭炮 / 重火力",
    "wb": "榴弹 / 投掷武装",
    "at": "格斗武器",
    "ba": "副武装",
    "sh": "盾牌",
    "ad": "特殊武装",
}


def load_lang(lang: str) -> dict:
    path = os.path.join(META_DIR, "language", lang, "lang_01.bin")
    with open(path, "rb") as f:
        d = f.read()
    _, _, str_off, _, _, tables_off = struct.unpack_from("<6I", d, 8)
    _, num_rows, row_size, _, _, data_off = struct.unpack_from("<6I", d, tables_off + 16)
    def rstr(off):
        if off == 0:
            return ""
        p = str_off + off
        return d[p : d.find(b"\x00", p)].decode("utf-8", errors="replace")
    out = {}
    for i in range(num_rows):
        k_off, v_off = struct.unpack_from("<QQ", d, data_off + i * row_size)
        out[rstr(k_off)] = rstr(v_off)
    return out


def fnv1_32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h * 0x01000193) ^ b) & 0xFFFFFFFF
    return h


def load_csvb_table(filename: str, tname: str):
    path = os.path.join(META_DIR, "boot_param_unpacked", filename)
    with open(path, "rb") as f:
        d = f.read()
    num_tables, col_info_off, str_off, _, _, tables_off = struct.unpack_from("<6I", d, 8)
    for ti in range(num_tables):
        toff = tables_off + ti * 40
        name = d[toff : toff + 16].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if name != tname:
            continue
        _, nr, rs, nc, cs, do = struct.unpack_from("<6I", d, toff + 16)
        cts = struct.unpack_from(f"<{nc}I", d, col_info_off + cs)
        offs, cur, max_align = [], 0, 4
        for ct in cts:
            sz = 8 if ct == 27 else 4
            if sz == 8:
                cur = (cur + 7) & ~7
                max_align = 8
            offs.append((cur, ct, sz))
            cur += sz
        def rstr(off):
            if off == 0 or str_off + off >= len(d):
                return ""
            p = str_off + off
            return d[p : d.find(b"\x00", p)].decode("utf-8", errors="replace")
        rows = []
        for r in range(nr):
            ro = do + r * rs
            row = []
            for o, ct, sz in offs:
                if ct == 27:
                    row.append(rstr(struct.unpack_from("<Q", d, ro + o)[0]))
                elif ct in (25, 10):
                    row.append(struct.unpack_from("<I", d, ro + o)[0])
                elif ct == 3:
                    row.append(struct.unpack_from("<f", d, ro + o)[0])
                else:
                    row.append(struct.unpack_from("<i", d, ro + o)[0])
            rows.append(row)
        return rows
    return []


# Worker global state
_W_TOC = None
_W_CPK = None
_W_POSE_CACHE = None


def _init_worker(toc_index):
    global _W_TOC, _W_CPK, _W_POSE_CACHE
    _W_TOC = toc_index
    _W_CPK = open(CPK_PATH, "rb")
    _W_POSE_CACHE = {}


def _run_job(job):
    kind = job["kind"]
    tmp_dir = os.path.join(MUSEUM_ROOT, "tools", "_tmp_dds", f"p{os.getpid()}")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        if kind == "ms":
            doc = None
            if job.get("is_transforming") and job.get("anim_pack"):
                try:
                    doc = gbo2_transform.convert_transforming_ms(
                        job["code"],
                        job["exhibit_id"],
                        job["game_dir"],
                        job["anim_pack"],
                        job["attached_weapons"],
                        _W_TOC,
                        _W_CPK,
                        tmp_dir,
                    )
                except Exception:
                    doc = None
            if doc is None:
                doc = gbo2_convert.convert_ms(
                    job["code"],
                    job["exhibit_id"],
                    job["game_dir"],
                    _W_TOC,
                    _W_CPK,
                    tmp_dir,
                    anim_pack=job["anim_pack"],
                    attached_weapons=job["attached_weapons"],
                    pose_cache=_W_POSE_CACHE,
                    hide_commander_antenna=job.get("hide_commander_antenna", False),
                )
            return (job["work_key"], job["exhibit_id"], job["code"], doc is not None)
        else:
            doc = gbo2_convert.convert_standalone_weapon(
                job["code"],
                job["exhibit_id"],
                job["game_dir"],
                _W_TOC,
                _W_CPK,
                tmp_dir,
            )
            return (job["work_key"], job["exhibit_id"], job["code"], doc is not None)
    except Exception as e:
        return (job["work_key"], job["exhibit_id"], job["code"], f"ERR:{e}")


def wp_code_to_model(wp_code: str, have_weapon_models: set) -> str:
    if not wp_code or wp_code == "-":
        return ""
    # e.g. wg_gnd_00_00 -> wg_gnd_00
    parts = wp_code.split("_")
    if len(parts) >= 3:
        cand = "_".join(parts[:3])
        if cand in have_weapon_models:
            return cand
    if wp_code in have_weapon_models:
        return wp_code
    return ""


def main():
    t0 = time.time()
    print("Loading CPK TOC and metadata tables...")
    toc = cpk_tool.read_toc(CPK_PATH)
    toc_index = {(e["dir"], e["file"]): e for e in toc}

    have_ms = set(
        e["dir"].split("/")[-1]
        for e in toc
        if e["dir"].startswith("unit/ms/") and e["file"].endswith("_Mdl.bin")
    )
    have_wpn = set(
        e["dir"].split("/")[-1]
        for e in toc
        if e["dir"].startswith("weapon/ms/") and e["file"].endswith("_Mdl.bin")
    )
    print(f"Found {len(have_ms)} MS models and {len(have_wpn)} weapon models in game.cpk")

    # Detect all transforming animation packs (containing a0_trns_fa0_un_anim.bin)
    trns_packs = set()
    with open(CPK_PATH, "rb") as cpk_f:
        for e in toc:
            if e["dir"] == "unit/ms/cmn_anim" and e["file"].endswith("_anim.fpk"):
                fpk = cpk_tool.extract_entry(cpk_f, e)
                if len(fpk) < 16:
                    continue
                _, cnt, tbl_off, _ = struct.unpack_from("<4sIII", fpk, 0)
                for ii in range(cnt):
                    nm = fpk[tbl_off + ii * 80 : tbl_off + ii * 80 + 64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                    if nm in ("a0_trns_fa0_un_anim.bin", "a0_awak_fa0_un_anim.bin"):
                        trns_packs.add(e["file"].replace("_anim.fpk", ""))
                        break
    print(f"Detected {len(trns_packs)} transforming MS animation packs (MS <-> MA)")

    cn1 = load_lang("cn")
    jp1 = load_lang("jp")
    us1 = load_lang("us")

    u_rows = load_csvb_table("unit_param.bin", "UNIQUE")
    uv_rows = load_csvb_table("unit_view_param.bin", "UNIQUE")
    wp_rows = load_csvb_table("weapon_param.bin", "UNIQUE")
    weu_rows = load_csvb_table("weapon_equip_param.bin", "UNIQUE")
    wem_rows = load_csvb_table("weapon_equip_param.bin", "MAIN")
    wei_rows = load_csvb_table("weapon_equip_param.bin", "INFIGHT")
    wv_rows = load_csvb_table("weapon_view_param.bin", "UNIQUE")
    wm_rows = load_csvb_table("weapon_view_param.bin", "MOUNT")
    wmp_rows = load_csvb_table("weapon_view_param.bin", "MOUNTPOS")

    uv_by_hash = {r[0]: r for r in uv_rows if r}
    wv_by_hash = {r[0]: r for r in wv_rows if r}
    mount_by_pair = {(r[0], r[1]): r for r in wm_rows if len(r) >= 14}
    anim_by_ms = {}
    for r in uv_rows:
        if len(r) >= 6 and isinstance(r[1], str) and isinstance(r[2], str) and r[2].startswith("ms_"):
            # Native unit_view_param.bin: col[5] == 1 is the primary MS-mode skeleton (e.g. zza_00 -> ms_187).
            # Never let a secondary col[5] == 0 row (e.g. zza_00 -> ms_079) overwrite the primary skeleton!
            if r[1] not in anim_by_ms or r[5] == 1:
                anim_by_ms[r[1]] = r[2]

    # Parse optional CLI filters (--ms-only, --codes c1,c2,...)
    ms_only = "--ms-only" in sys.argv
    filter_codes = None
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--codes" and idx_a + 1 < len(sys.argv):
            filter_codes = set(c.strip() for c in sys.argv[idx_a + 1].split(",") if c.strip())

    NAME_OVERRIDES = {
        "rjj_00": "Ｒ・贾贾",
        "baw_00": "龙飞",
        "f9y_00": "星团高达",
        "jde_00": "杰刚Ｄ型（护卫队规格）",
    }
    HAND_BONES = {"RightWeapon", "LeftWeapon", "LeftWeapon1", "RightWeapon1", "BothWeapon", "RightSubWeapon", "LeftSubWeapon"}

    weu_by_uid = {r[0]: r for r in weu_rows if r}
    wem_by_uid = {r[0]: r for r in wem_rows if r}
    wei_by_uid = {r[0]: r for r in wei_rows if r}

    # Build per-work exhibits (MS + standalone weapons)
    work_catalogs = {w["key"]: [] for w in WORKS}
    work_weapons = {w["key"]: {} for w in WORKS}  # w_model_code -> (wp_code, cn_name, jp_name, en_name)
    jobs = []
    unmapped = []

    for uid, r in enumerate(u_rows):
        code = r[0]
        if code not in have_ms:
            continue
        sid = r[3]
        faction = r[4]
        w = SID_TO_WORK.get(sid)
        if w is None:
            unmapped.append((code, sid))
            w = SID_TO_WORK[0]  # fallback to GBO2_ORIG
        wkey = w["key"]
        game_dir = os.path.join(MUSEUM_ROOT, "games", wkey.lower())

        cn_name = NAME_OVERRIDES.get(code) or cn1.get(f"$ms_{code}", "") or jp1.get(f"$ms_{code}", "") or us1.get(f"$ms_{code}", "") or code
        jp_name = jp1.get(f"$ms_{code}", "")
        en_name = us1.get(f"$ms_{code}", "") or code
        brief = cn1.get(f"$brief_{code}", "") or jp1.get(f"$brief_{code}", "")

        # 100% Pure Official GBO2 Hangar Assembly via unit_view_param + weapon_equip_param + weapon_view_param (UNIQUE/MOUNT/MOUNTPOS)
        uh = fnv1_32(code)
        uv = uv_by_hash.get(uh)
        weu = weu_by_uid.get(uid, [])
        wem = wem_by_uid.get(uid, [])
        wei = wei_by_uid.get(uid, [])

        # Collect all equippable 3D weapons for the standalone weapon gallery (exact step-3/step-2 weapon ID columns)
        all_gallery_wids = []
        if len(weu) > 1:
            all_gallery_wids.extend(weu[c] for c in range(1, len(weu), 3) if 0 < weu[c] < len(wp_rows))
        if len(wem) > 1:
            all_gallery_wids.extend(wem[c] for c in range(1, len(wem), 2) if 0 < wem[c] < len(wp_rows))
        if len(wei) > 1:
            all_gallery_wids.extend(wei[c] for c in range(1, len(wei), 2) if 0 < wei[c] < len(wp_rows))
        for wid in all_gallery_wids:
            wpc = wp_rows[wid][0]
            wm = wp_code_to_model(wpc, have_wpn)
            if wm and wm not in work_weapons[wkey]:
                w_cn = cn1.get(f"$weapon_{wpc}", "") or jp1.get(f"$weapon_{wpc}", "") or us1.get(f"$weapon_{wpc}", "") or wm
                w_jp = jp1.get(f"$weapon_{wpc}", "")
                w_en = us1.get(f"$weapon_{wpc}", "") or wm
                w_brief = cn1.get(f"$brief_{wpc}", "") or f"{cn_name} 可装备武装（{wm}）"
                work_weapons[wkey][wm] = (wpc, w_cn, w_jp, w_en, w_brief)

        # Default Hangar Loadout: default main (weu[1] or wem[1]) + default melee (wei[1]) + default sub-weapons (weu[4,7,...,46])
        default_wids = []
        main_wid = (weu[1] if len(weu) > 1 and 0 < weu[1] < len(wp_rows) else (wem[1] if len(wem) > 1 and 0 < wem[1] < len(wp_rows) else 0))
        melee_wid = wei[1] if len(wei) > 1 and 0 < wei[1] < len(wp_rows) else 0
        sub_wids = [weu[c] for c in range(4, len(weu), 3) if 0 < weu[c] < len(wp_rows)]
        for wid in [main_wid, melee_wid] + sub_wids:
            if wid > 0 and wid not in default_wids:
                default_wids.append(wid)

        attached = []
        attached_keys = set()
        def _add_mount(wm_c, bn_c, tx=0.0, ty=0.0, tz=0.0, rx=0.0, ry=0.0, rz=0.0, sc=1.0):
            if not wm_c or not bn_c or bn_c == "-" or wm_c not in have_wpn or wm_c.startswith("au_"):
                return
            key = (wm_c, bn_c, round(tx, 3), round(ty, 3), round(tz, 3))
            if key in attached_keys:
                return
            attached_keys.add(key)
            attached.append((wm_c, bn_c, tx, ty, tz, rx, ry, rz, sc))

        for wid in default_wids:
            wpc = wp_rows[wid][0]
            wh = fnv1_32(wpc)
            wv = wv_by_hash.get(wh)
            if not wv:
                continue
            nm = min(wv[1], 12)
            mr = mount_by_pair.get((uh, wh))
            for k in range(nm):
                m_c = wv[18 + 2 * k]
                b_c = wv[19 + 2 * k]
                if not m_c or m_c == "-":
                    continue
                if mr and 0 < mr[2 + k] < len(wmp_rows):
                    mp_r = wmp_rows[mr[2 + k]]
                    _add_mount(m_c, mp_r[0], mp_r[1], mp_r[2], mp_r[3], mp_r[4], mp_r[5], mp_r[6], mp_r[7])
                elif b_c and b_c != "-" and b_c not in HAND_BONES:
                    _add_mount(m_c, b_c)

        # Official Bandai Namco body part visibility flag (unit_view_param col 3=パーツ番号, col 4=パーツ表示: 1,0 -> hide obj_ba00)
        hide_ba00 = bool(uv and uv[3] == 1 and uv[4] == 0)

        ex_id = len(work_catalogs[wkey]) + 1
        fac_label = FACTION_NAMES.get(faction, "其他势力")
        work_catalogs[wkey].append({
            "id": ex_id,
            "code": code,
            "arena": fac_label,
            "collection": ["机体", fac_label],
            "pilot": en_name,
            "machine": cn_name,
            "pilot_jp": jp_name,
            "description": brief,
            "parts": [],
        })
        apack = anim_by_ms.get(code, "")
        if filter_codes is None or code in filter_codes:
            jobs.append({
                "kind": "ms",
                "work_key": wkey,
                "exhibit_id": ex_id,
                "code": code,
                "game_dir": game_dir,
                "anim_pack": apack,
                "is_transforming": apack in trns_packs,
                "attached_weapons": attached,
                "hide_commander_antenna": hide_ba00,
            })

    # Add standalone weapon exhibits per work (Scheme C!)
    total_wpn_jobs = 0
    for w in WORKS:
        wkey = w["key"]
        game_dir = os.path.join(MUSEUM_ROOT, "games", wkey.lower())
        for wm, (wpc, w_cn, w_jp, w_en, w_brief) in sorted(work_weapons[wkey].items()):
            ex_id = len(work_catalogs[wkey]) + 1
            prefix = wm.split("_")[0]
            wcat = WEAPON_PREFIX_CAT.get(prefix, "其他武装")
            work_catalogs[wkey].append({
                "id": ex_id,
                "code": wm,
                "arena": wcat,
                "collection": ["武器", wcat],
                "pilot": w_en,
                "machine": w_cn,
                "pilot_jp": w_jp,
                "description": w_brief,
                "parts": [],
            })
            if not ms_only and filter_codes is None:
                jobs.append({
                    "kind": "weapon",
                    "work_key": wkey,
                    "exhibit_id": ex_id,
                    "code": wm,
                    "game_dir": game_dir,
                })
                total_wpn_jobs += 1

    print(f"Planned {len(jobs)} total conversion jobs ({len(jobs) - total_wpn_jobs} MS + {total_wpn_jobs} weapons) across {len(WORKS)} works. Unmapped={len(unmapped)}")

    # Write catalog.json only on full build (preserve manually enriched nt/gbo2_orig names on --ms-only / --codes)
    if not ms_only and filter_codes is None:
        for w in WORKS:
            wkey = w["key"]
            cat_dir = os.path.join(MUSEUM_ROOT, "games", wkey.lower(), "assets")
            os.makedirs(cat_dir, exist_ok=True)
            cat = {
                "schema": 1,
                "game": wkey,
                "count": len(work_catalogs[wkey]),
                "opponents": work_catalogs[wkey],
            }
            with open(os.path.join(cat_dir, "catalog.json"), "w", encoding="utf-8") as f:
                json.dump(cat, f, ensure_ascii=False, indent=2)

    # Run parallel conversion
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Starting parallel conversion with {n_workers} workers...")
    ok_cnt, fail_cnt = 0, 0
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(toc_index,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_run_job, jobs, chunksize=4), 1):
            wkey, ex_id, code, status = res
            if status is True:
                ok_cnt += 1
            else:
                fail_cnt += 1
                if fail_cnt <= 20:
                    print(f"  [FAIL] {wkey} #{ex_id} {code}: {status}")
            if i % 100 == 0 or i == len(jobs):
                elapsed = time.time() - t0
                print(f"  Progress: {i}/{len(jobs)} ({ok_cnt} ok, {fail_cnt} fail) [{elapsed:.1f}s]", flush=True)

    print(f"DONE in {time.time() - t0:.1f}s: ok={ok_cnt}, fail={fail_cnt}")


if __name__ == "__main__":
    main()
