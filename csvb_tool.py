#!/usr/bin/env python3
"""Parser for GBO2 CSVBv4.3 binary tables."""
import struct
import sys


def parse_csvb(path: str):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"CSVBv4.3", f"Not CSVBv4.3: {data[:8]!r}"
    num_tables, col_info_off, col_names_off, str_pool_off, str_pool_off2, tables_off = struct.unpack_from(
        "<6I", data, 8
    )

    def read_cstr(base: int, off: int) -> str:
        p = base + off
        if p >= len(data):
            return ""
        end = data.find(b"\x00", p)
        if end < 0:
            end = len(data)
        return data[p:end].decode("utf-8", errors="replace")

    tables = {}
    for ti in range(num_tables):
        toff = tables_off + ti * 40
        tname = data[toff : toff + 16].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        unk, num_rows, row_size, num_cols, col_start, data_off = struct.unpack_from("<6I", data, toff + 16)
        cols = []
        # Each column descriptor at col_info_off + (col_start + ci) * 16 ? Let's check stride!
        # Wait: let's compute stride from (col_names_off - col_info_off) / total_cols
        tables[tname] = {
            "unk": unk,
            "num_rows": num_rows,
            "row_size": row_size,
            "num_cols": num_cols,
            "col_start": col_start,
            "data_off": data_off,
        }

    total_cols = sum(t["num_cols"] for t in tables.values())
    col_stride = (col_names_off - col_info_off) // total_cols if total_cols else 0
    return {
        "data": data,
        "col_info_off": col_info_off,
        "col_names_off": col_names_off,
        "str_pool_off": str_pool_off,
        "str_pool_off2": str_pool_off2,
        "col_stride": col_stride,
        "tables": tables,
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        info = parse_csvb(p)
        print(f"=== {p} === col_stride={info['col_stride']} str_pool={info['str_pool_off']}/{info['str_pool_off2']} len={len(info['data'])}")
        for k, v in info["tables"].items():
            print(" ", k, v)
        # Dump first 5 column descriptors
        d = info["data"]
        ci_off = info["col_info_off"]
        cs = info["col_stride"]
        cn_off = info["col_names_off"]
        for i in range(min(10, sum(t["num_cols"] for t in info["tables"].values()))):
            raw = d[ci_off + i * cs : ci_off + (i + 1) * cs]
            vals = struct.unpack(f"<{cs//4}I", raw) if cs % 4 == 0 else raw
            print(f"   col[{i}]: {vals} hex={raw.hex()}")
        print("   col_names sample:", d[cn_off : cn_off + 120])
        print("   str_pool sample:", d[info["str_pool_off"] : info["str_pool_off"] + 160])
