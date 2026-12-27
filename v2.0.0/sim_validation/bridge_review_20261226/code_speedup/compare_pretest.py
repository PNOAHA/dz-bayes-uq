#!/usr/bin/env python3
"""Bitwise compare of all pretest blocks. Read only. Signatures may differ."""
import argparse, hashlib, io, json, struct
from pathlib import Path
import numpy as np

BLOCK_CLOCKS = "bank_s mix_s audit_s elapsed pid end".split()
ROW_CLOCKS = "prep_s attempt_s first_s extra_s extract_s".split()
def unseal(p):
    raw = p.read_bytes()
    if len(raw) <= 32 or hashlib.sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError("bad checksum " + str(p))
    return raw[32:]

def exact(a, b, key):
    if type(a) is not type(b):
        raise ValueError(f"{key}: type {type(a).__name__} vs {type(b).__name__}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{key}: fields {sorted(a.keys() ^ b.keys())}")
        for k in a:
            exact(a[k], b[k], f"{key}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"{key}: count")
        for i, (x, y) in enumerate(zip(a, b)):
            exact(x, y, f"{key}[{i}]")
    elif isinstance(a, float):
        if struct.pack("<d", a) != struct.pack("<d", b):
            raise ValueError(f"{key}: {a!r} vs {b!r}")
    else:
        if a != b:
            raise ValueError(f"{key}: {a!r} vs {b!r}")

def load(p):
    with np.load(io.BytesIO(unseal(p)), allow_pickle=False) as z:
        doc = json.loads(z["meta"].tobytes())
        meta = doc["meta"]
        hist = {}
        for k in z.files:
            if k == "meta":
                continue
            h = z[k]
            hist[k] = (h.dtype.str, tuple(h.shape), hashlib.sha256(h.tobytes(order="C")).hexdigest())
    for key in BLOCK_CLOCKS:
        if key not in meta:
            raise ValueError(f"{p}: missing {key}")
        meta.pop(key)
    for row in meta["rows"]:
        for key in ROW_CLOCKS:
            if key not in row:
                raise ValueError(f"{p}: missing row {key}")
            row.pop(key)
    return meta, hist, doc.get("signature")

def bname(b):
    return "b-01.npz" if b < 0 else f"b{b:03d}.npz"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--original",type=Path,required=True,help="Original pretest data directory")
    ap.add_argument("--speedup",type=Path,required=True,help="Speedup pretest data directory")
    opts = ap.parse_args()
    A, B = opts.original.resolve(strict=True), opts.speedup.resolve(strict=True)
    if A==B or not A.is_dir() or not B.is_dir():
        ap.error("Two distinct pretest data directories are required")
    OUT = opts.output.resolve()
    if any(OUT.is_relative_to(d) for d in (A,B)):
        ap.error("Choose an unused output outside the inputs")
    n = 0
    diffs = []
    missing = []
    sigs = {"original": set(), "speedup": set()}
    for s in range(1, 13):
        for r in range(20):
            d = f"s{s:02d}_r{r:03d}"
            for b in range(-1, 100):
                pa = A / d / bname(b)
                pb = B / d / bname(b)
                if not pa.is_file() or not pb.is_file():
                    missing.append(f"{d}/{bname(b)} A={pa.is_file()} B={pb.is_file()}")
                    continue
                try:
                    ma, ha, sa = load(pa)
                    mb, hb, sb = load(pb)
                    sigs["original"].add(sa)
                    sigs["speedup"].add(sb)
                    exact(ma, mb, f"{d}/{bname(b)}.meta")
                    exact(ha, hb, f"{d}/{bname(b)}.hist")
                except Exception as e:
                    diffs.append(str(e))
                    if len(diffs) >= 20:
                        break
                n += 1
            if len(diffs) >= 20:
                break
        if len(diffs) >= 20:
            break
    ok = n == 24240 and not diffs and not missing
    report = dict(compared=n, expected=24240, missing=missing[:20], differences=diffs,
                  bitwise=ok, signatures={k: sorted(v) for k, v in sigs.items()},
                  excluded_timing=BLOCK_CLOCKS + ROW_CLOCKS)
    with OUT.open("x",encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(bitwise=ok, compared=n, diffs=len(diffs), missing=len(missing))))
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
