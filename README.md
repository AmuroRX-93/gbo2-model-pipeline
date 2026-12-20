# gbo2-model-pipeline

A reverse-engineered 3D Mobile Suit extraction, PBR/BFCC material, cable IK, and MS ↔ MA / NT-D transformation pipeline for **Mobile Suit Gundam Battle Operation 2 (GBO2 / PC `game.cpk`)**.

Every geometry, visibility, material, recoloring, and animation rule is backed directly by native game binary tables and formats (`CPK`, `CSVB`, `BFMDLH`, `BFMDLSUBMESH`, `BFMDLNODE`, `BFCC`, `BFANIMH`, `unit_defcol.fpk`, `unit_emissive.bin`, `unit_view_param.bin`) — **zero heuristic guessing or per-unit hardcoded hacks**.

---

## Showcase

![GBO2 Pipeline & Native Transform Showcase](docs/showcase.png)
*Native `BFMDLH` + `BFCC` recoloring + `BFANIMH` MS ↔ MA transformations (Alex CA, Qubeley, Baund Doc MA, Delta Gundam MA, Delta Kai MA, Ga-Zowmn MA — rendered in Godot).*

---

## Modules

| Module | Description |
| :--- | :--- |
| `cpk_tool.py` | Reads CRIWARE `CPK` table-of-contents (`@UTF`) directly from `game.cpk` and decompresses `CRILAYLA`-compressed payloads on the fly without unpacking the entire archive. |
| `csvb_tool.py` | Parses GBO2's binary `CSVB` parameter tables (`unit_param`, `unit_view_param.bin`, `unit_emissive.bin`, `weapon_param`, etc.). |
| `gbo2_convert.py` | Core Mobile Suit, weapon, and shield converter: parses `BFMDLH` skeletons/meshes, decodes `BFMDLSUBMESH` mixed 16/32-bit index buffers, applies `BFCC` color-mask recoloring (`unit_defcol.fpk`), unpacks `R+A` normal + `G` AO textures, applies native `unit_emissive.bin` eye/sensor glow, and solves `ik_*` power/energy cables with native rest lengths. |
| `gbo2_transform.py` | Native `BFANIMH` multi-keyframe animation exporter for transforming Mobile Suits (**MS ↔ MA** wave-rider / flight forms, **NT-D** / **EXAM** / **HADES** / **Destroy Mode** armor transformations). |
| `gbo2_works.py` | Universal Century series/work taxonomy mapping `series_id` to canonical works. |
| `build_all_gbo2.py` | Parallel batch builder across all Mobile Suits in `game.cpk`, resolving primary MS skeletons via `unit_view_param.bin` (`col[5] == 1`) and automatically detecting & exporting transforming units. |

---

## Key Reverse-Engineering Notes

- **`BFMDLSUBMESH` Native Index Width (`bit 16`)**:
  - Submesh `flags & 0x10000` (`bit 16`) indicates 32-bit `uint32` indices vs. 16-bit `uint16` indices. Using the native flag instead of a naive byte-size heuristic (`idx_bytes == idx_count * 4`, which misclassifies small 4-triangle eye/sensor meshes padded to 16-byte alignment) fixes 3,979 eye/sensor submeshes across 780 Mobile Suits.
- **`BFMDLNODE` Native Transform-Duplicate Filter (`Lo0_change_ma*`)**:
  - Filters hidden transform-only duplicate submeshes by checking the native parent bone name prefix (`Lo0_change_ma*`) rather than mesh name patterns, preserving genuine MS parts like rear skirts (`obj_bk00` on Qubeley / Qubeley Mk-II) and heads (`obj_hd00` on Gustav Karl).
- **`BFCC` & Parent-MS Weapon Recoloring**:
  - Applies `BFCC` 4-channel color masks (`unit_defcol.fpk`) to both Mobile Suit bodies and shared/reused weapons & funnels using the parent MS's `BFCC` palette override.
- **Channel-Packed Normal & AO Maps (`R+A` + `G`)**:
  - Unpacks GBO2's BC3-compressed normal/AO textures: `R` and `A` hold tangent-space `X`/`Y` (with `Z` reconstructed), while `G` carries ambient occlusion (`AO`).
- **Native `unit_emissive.bin` Sensor & Eye Glow**:
  - Reads exact `(r, g, b, intensity)` per `(ms_code, emi_slot)` from `unit_emissive.bin` instead of guessing emissive colors.
- **Native `ik_*` Cable Solver**:
  - Reads exact `Pipe_start_*` / `Pipe_end_*` socket bones and native `Mdl.bin` segment rest lengths to reconstruct curved energy cables with cubic Hermite interpolation.
- **Primary Skeleton Resolution (`unit_view_param.bin` `col[5] == 1`)**:
  - Selecting the primary MS skeleton strictly where `col[5] == 1` in `unit_view_param.bin` prevents secondary/MA-form entries from overwriting the base MS skeleton (e.g., Enhanced ZZ Gundam `ms_187`).
- **Native `BFANIMH` Transformation Clips (`gbo2_transform.py`)**:
  - Exports full multi-keyframe bone translation/rotation/scale tracks and visibility switches directly from native `BFANIMH` clips for MS ↔ MA and NT-D / armor-open animations.

---

## Requirements

- Python 3.10+
- `numpy`
- `Pillow`
- `ffmpeg` (optional, for fast BCn `.dds` decoding if not using a pure-Python DDS decoder)

```bash
pip install -r requirements.txt
```

---

## Usage

Set environment variables pointing to your legally obtained GBO2 PC client `game.cpk`, unpacked boot parameter metadata directory, and desired output directory:

```bash
export GBO2_CPK_PATH="/path/to/GBO2/game.cpk"
export GBO2_META_DIR="/path/to/extracted_meta"
export GBO2_EMISSIVE_BIN="/path/to/extracted_meta/boot_param_unpacked/unit_emissive.bin"
export GBO2_OUT_DIR="./output"

# Inspect the CPK table of contents
python3 cpk_tool.py "$GBO2_CPK_PATH" cpk_toc.tsv

# Batch-convert all Mobile Suits (including MS <-> MA / NT-D transforms)
python3 build_all_gbo2.py
```

---

## Legal / Disclaimer

This repository contains **only original reverse-engineered format parsers and conversion code**. **No game binaries, `.cpk` archives, models, textures, animations, or copyrighted Bandai Namco / Sunrise assets are included.** You must supply your own legally obtained game files.

## License

MIT License — see [LICENSE](LICENSE).
