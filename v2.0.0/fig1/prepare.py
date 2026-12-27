"""Rebuild Figure 1 sample coordinates and smoothed tectonic traces offline.

The original regional PDF, if supplied, permits a second comparison in
page coordinates. It is optional and never used to render the relief.
"""
import argparse
import csv
import gzip
import io
import json
import re
import sys
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
from local_cache import ROOT, DATA
from describe_inputs import sha
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O to enable consistency checks.")

LEDGER = ROOT.parent / "stage1_freeze_20261226" / "numbers_ledger_v1.json.gz"
SAMPLES = "Fig1_study_area_samples.csv"
GEOMETRY = "frozen_geometry.json"


def sample_table(ledger):
    with gzip.open(ledger, "rb") as stream:
        records = json.load(stream)["entries"]
    values = {r["id"]: r["raw_value"] for r in records
              if r["id"].startswith(("Geo.", "Summary.sites"))}
    names = [key[4:-6] for key in values if key.endswith(".basin")]
    assert len(names) == len(set(names)) == 15
    # Site numbers follow the first occurrence of an exact coordinate pair.
    sites = {}
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["sample", "basin", "lon", "lat", "n", "site"])
    for sample in names:
        basin, lon, lat, n = (values[f"Geo.{sample}.{key}"]
                              for key in ("basin", "lon", "lat", "n"))
        site = sites.setdefault((lon, lat), len(sites) + 1)
        writer.writerow([sample, basin, lon, lat, n, site])
    assert len(sites) == values["Summary.sites"] == 11
    return buffer.getvalue().encode("utf-8")


def smooth(controls, closed):
    """Four Chaikin passes as in the original geo_primitives.py."""
    points = np.asarray(controls, dtype=float)
    for _ in range(4):
        p, q = (points, np.roll(points, -1, axis=0)) if closed else (points[:-1], points[1:])
        cut = np.stack((0.75*p + 0.25*q, 0.25*p + 0.75*q), axis=1).reshape(-1, 2)
        points = cut if closed else np.vstack((points[0], cut, points[-1]))
    return points


def geometry():
    data = json.loads((DATA / GEOMETRY).read_bytes())
    assert data["extent"] == [105, 135, 38, 55]
    for group in ("basins", "structures"):
        assert len(data[group]) == 3
        for name, trace in data[group].items():
            points = smooth(trace["controls"], closed=group == "basins")
            assert np.array_equal(points, trace["vertices"]), name
            trace["vertices"] = points.tolist()
    return data


def pdfpaths(p):
    # Parse this one hash-pinned, single-page Matplotlib PDF, in page points.
    assert sha(p)=='085e9c6209c08981e8b684f0c013cd5fbc1578f3fbe9d7f21323ab8a99e75471'
    raw=p.read_bytes()
    for m in re.finditer(rb'\bstream\n',raw):
        try: body=zlib.decompress(raw[m.end():]).decode('latin1')
        except zlib.error: continue
        if ' re W n' in body and '325.512 267.' in body: break
    else: raise ValueError("No regional map")
    rect=re.search(r'q ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n',body)
    x,y,w,h=map(float,rect.groups())
    def page(xy):
        return np.array([x,y])+(np.array(xy)-[105,38])*[w/30,h/17]
    polygons=[np.array([ln.split()[:2] for ln in s.splitlines()],float)
              for s in re.findall(r'^((?:[\d.]+ [\d.]+ [ml]\n)+)',body,re.M)]
    assert [len(polygons[i]) for i in (29,30,31,33,34,35)]==[240,176,208,21,112,112]
    assert body.count('[ 9.6 4.8 ] 0 d')>=2
    return page,polygons

def compare_original_pdf(path, data):
    from matplotlib.path import Path as MPath
    from matplotlib.patches import FancyArrowPatch
    page, paths = pdfpaths(path)
    checks = {}

    def check(key, actual, index):
        error = float(np.max(np.abs(actual - paths[index])))
        assert error < 1.1e-6, (key, error)
        checks[key] = {"vertices": len(actual), "max_abs_error_pt": error}

    for i, (key, basin) in enumerate(data["basins"].items()):
        check(key, page(basin["vertices"]), 29 + i)
    for i, (key, trace) in enumerate(data["structures"].items()):
        points = page(trace["vertices"])
        if key == "Tanlu":
            # The earlier vector export simplified this one trace.
            points = MPath(points).cleaned(simplify=True).vertices[:-1]
        check(key, points, 33 + i)
    for i, key in enumerate(("MOS", "Solonker")):
        check(key + " barb", page(data["thrusts"][key]), 40 + i)
    for key, index in zip(("Tanlu NE", "Tanlu SW", "Palaeo-Pacific"), (37, 39, 43)):
        arrow = data["arrows"][key]
        width, scale = (2.4, 18) if key == "Palaeo-Pacific" else (0.9, 8)
        patch = FancyArrowPatch(page(arrow["start"]), page(arrow["end"]),
                                arrowstyle="-|>", lw=width, mutation_scale=scale)
        vertices = patch.get_path().vertices
        check(key + " head", vertices[3:6], index)
        check(key + " tail", vertices[:1], index - 1)
    return checks


def prepare(ledger, original_pdf=None):
    samples = sample_table(ledger)
    assert samples == (DATA / SAMPLES).read_bytes(), "Sample table differs"
    data = geometry()
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert encoded == (DATA / GEOMETRY).read_bytes(), "Geometry differs"
    if original_pdf is not None:
        print(json.dumps(compare_original_pdf(original_pdf, data), indent=2))
    return {SAMPLES: samples, GEOMETRY: encoded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER, help="Compressed numerical ledger")
    parser.add_argument("--original-pdf", type=Path, help="Optional original regional map PDF")
    parser.add_argument("--output-dir", type=Path, help="Save verified inputs in a fresh directory")
    args = parser.parse_args()
    records = prepare(args.ledger, args.original_pdf)
    if args.output_dir is not None:
        args.output_dir.mkdir(exist_ok=True, parents=True)
        for name, payload in records.items():
            with (args.output_dir / name).open("xb") as stream:
                stream.write(payload)
    print("Verified 15 samples, 11 sites and 6 smoothed tectonic traces.")
