#!/usr/bin/env python3
"""CRIWARE CPK TOC indexer and CRILAYLA extractor for GBO2 game.cpk."""
import collections
import os
import struct
import sys


def decrypt_utf(data: bytes) -> bytes:
    if data[:4] == b"@UTF":
        return data
    out = bytearray(len(data))
    m, t = 0x655F, 0x4115
    for i, b in enumerate(data):
        out[i] = b ^ (m & 0xFF)
        m = (m * t) & 0xFFFF
    return bytes(out)


def read_val(data: bytes, pos: int, ftype: int, get_str, dat_off: int):
    if ftype == 0:
        return struct.unpack_from(">B", data, pos)[0], pos + 1
    if ftype == 1:
        return struct.unpack_from(">b", data, pos)[0], pos + 1
    if ftype == 2:
        return struct.unpack_from(">H", data, pos)[0], pos + 2
    if ftype == 3:
        return struct.unpack_from(">h", data, pos)[0], pos + 2
    if ftype == 4:
        return struct.unpack_from(">I", data, pos)[0], pos + 4
    if ftype == 5:
        return struct.unpack_from(">i", data, pos)[0], pos + 4
    if ftype == 6:
        return struct.unpack_from(">Q", data, pos)[0], pos + 8
    if ftype == 7:
        return struct.unpack_from(">q", data, pos)[0], pos + 8
    if ftype == 8:
        return struct.unpack_from(">f", data, pos)[0], pos + 4
    if ftype == 0xA:
        (off,) = struct.unpack_from(">I", data, pos)
        return get_str(off), pos + 4
    if ftype == 0xB:
        off, sz = struct.unpack_from(">II", data, pos)
        return data[dat_off + off : dat_off + off + sz], pos + 8
    raise ValueError(f"Unknown ftype {ftype}")


def parse_utf(data: bytes):
    data = decrypt_utf(data)
    assert data[:4] == b"@UTF", f"Bad UTF magic: {data[:4]!r}"
    rows_offset, strings_offset, data_offset, _, num_fields, row_len, num_rows = struct.unpack_from(
        ">IIIIHHI", data, 8
    )
    rows_off, str_off, dat_off = 8 + rows_offset, 8 + strings_offset, 8 + data_offset

    def get_str(off: int) -> str:
        end = data.index(b"\x00", str_off + off)
        return data[str_off + off : end].decode("utf-8", errors="replace")

    fields, pos = [], 32
    for _ in range(num_fields):
        flags = data[pos]
        pos += 1
        (name_off,) = struct.unpack_from(">I", data, pos)
        pos += 4
        storage, ftype = flags & 0xF0, flags & 0x0F
        const_val = None
        if storage == 0x30:
            const_val, pos = read_val(data, pos, ftype, get_str, dat_off)
        fields.append((get_str(name_off), storage, ftype, const_val))

    rows = []
    for r in range(num_rows):
        rpos = rows_off + r * row_len
        row = {}
        for name, storage, ftype, const_val in fields:
            if storage == 0x10:
                row[name] = None
            elif storage == 0x30:
                row[name] = const_val
            elif storage == 0x50:
                row[name], rpos = read_val(data, rpos, ftype, get_str, dat_off)
        rows.append(row)
    return rows


def decompress_crilayla(src: bytes) -> bytes:
    if src[:8] != b"CRILAYLA":
        return src
    uncomp_size, header_off = struct.unpack_from("<II", src, 8)
    raw_prefix = src[16 + header_off : 16 + header_off + 0x100]
    out = bytearray(uncomp_size + 0x100)
    out[:0x100] = raw_prefix

    # Bit reader reads backwards from 16 + header_off - 1
    in_end = 16 + header_off
    bit_buf = 0
    bit_cnt = 0
    pos = in_end

    def get_bits(n: int) -> int:
        nonlocal bit_buf, bit_cnt, pos
        val = 0
        while n > 0:
            if bit_cnt == 0:
                pos -= 1
                bit_buf = src[pos]
                bit_cnt = 8
            take = min(n, bit_cnt)
            shift = bit_cnt - take
            val = (val << take) | ((bit_buf >> shift) & ((1 << take) - 1))
            bit_cnt -= take
            n -= take
        return val

    out_pos = uncomp_size - 1
    while out_pos >= 0:
        if get_bits(1) == 1:
            back_off = get_bits(13) + 3
            length = 3
            for bits in (2, 3, 5, 8):
                v = get_bits(bits)
                length += v
                if v != (1 << bits) - 1:
                    break
            else:
                while True:
                    v = get_bits(8)
                    length += v
                    if v != 255:
                        break
            for _ in range(length):
                out[0x100 + out_pos] = out[0x100 + out_pos + back_off]
                out_pos -= 1
                if out_pos < 0:
                    break
        else:
            out[0x100 + out_pos] = get_bits(8)
            out_pos -= 1
    return bytes(out)


def read_toc(cpk_path: str):
    with open(cpk_path, "rb") as f:
        assert f.read(4) == b"CPK "
        _, cpk_size = struct.unpack("<IQ", f.read(12))
        hdr = parse_utf(f.read(cpk_size))[0]
        toc_off = hdr["TocOffset"]
        content_off = hdr["ContentOffset"]
        base_off = min(content_off, toc_off)
        f.seek(toc_off)
        assert f.read(4) == b"TOC "
        _, tsz = struct.unpack("<IQ", f.read(12))
        rows = parse_utf(f.read(tsz))
    entries = []
    for r in rows:
        entries.append(
            {
                "id": r.get("ID"),
                "dir": r.get("DirName") or "",
                "file": r.get("FileName") or "",
                "offset": (r.get("FileOffset") or 0) + base_off,
                "size": r.get("FileSize") or 0,
                "extract_size": r.get("ExtractSize") or 0,
            }
        )
    return entries


def extract_entry(cpk_file, entry: dict) -> bytes:
    cpk_file.seek(entry["offset"])
    raw = cpk_file.read(entry["size"])
    if raw[:8] == b"CRILAYLA":
        return decompress_crilayla(raw)
    return raw


if __name__ == "__main__":
    cpk_path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GBO2_CPK_PATH", "game.cpk")
    out_tsv = sys.argv[2] if len(sys.argv) > 2 else "cpk_toc.tsv"
    entries = read_toc(cpk_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_tsv)), exist_ok=True)
    top = collections.Counter()
    second = collections.Counter()
    with open(out_tsv, "w", encoding="utf-8") as out:
        out.write("id\tdir\tfile\toffset\tsize\textract_size\n")
        for e in entries:
            out.write(f"{e['id']}\t{e['dir']}\t{e['file']}\t{e['offset']}\t{e['size']}\t{e['extract_size']}\n")
            parts = e["dir"].split("/") if e["dir"] else ["<root>"]
            top[parts[0]] += 1
            second["/".join(parts[:2])] += 1
    print("TOTAL_FILES:", len(entries))
    print("TOP_DIRS:", top.most_common(30))
    print("SECOND_DIRS:", second.most_common(40))
