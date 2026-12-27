"""Verify each plotted series against the released data before rendering."""

import csv
import hashlib
import json
import math
import gzip
import statistics
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with -B and without -O. Verification uses assertions.")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
S1, S2 = BASE / "stage1_freeze_20261226", BASE / "stage2_figures_tables_20261226"
K = ("S1", "S2", "S3")
METHODS = ("central", "boot", "pooled")
# SHA-256 pins for the public ledger, analysis tables and plot inputs.
REFERENCE_HASHES = {
    "numbers_ledger_v1.json.gz": "2ad08dadca6f27a0067999e72e991620abfa39dee9da68942799721abdebc312",
    "Table1_posterior_weights_stability.csv": "a8f7afa03bcea861e4279c768592063fcbaceef59bc745f930b1c35ce2296e5a",
    "variance.csv": "b88496a5a0561f4cc3e7f35d46b6f5e4d8d0174a77851cc6432c398e34807f0b",
    "TableS5_shift_and_coupled_grid_grades.csv": "ff65f6c2899c6b94414e9a8d9c3a272b1d77bccf42e936db506e4f089a500368",
    "Table3_sim_coverage_false_hard.csv": "73e25a5020706ecdd901aedcfb56a0350e03cf253e8b08d64c6ea0520b72a060"
}
PLOT_HASHES = {
    "Fig2_weights_uncertainty.csv": "23ee3a62950426a1549d13442182045397d5acfcffe8342532aab7a81d4918ac",
    "Graphical_Abstract.csv": "01f5e7422834a201843ea63039ce9821813d7014a1cf5c7863315df186150a2a",
    "Fig3_width_scan.csv": "5bf15f335c8823f5399317f8397df903e9201f24f7d4f70a81794ace28504546",
    "Fig2_ternary.csv": "402ef089aa8a0630708321c61d6eb7379cd2a86b8a87f26a508629b64c2deb6c",
    "Graphical_Abstract_ternary.csv": "402ef089aa8a0630708321c61d6eb7379cd2a86b8a87f26a508629b64c2deb6c",
    "Fig3_variance_decomposition.csv": "cef5259ab4a68427ecccb5622e711c5c18a462e7dd0bc00645ad5b027be74178",
    "FigS3_independent_shift_response_surface.csv": "d85d2b3a601e8f837ee9eeb1bf4e2b5b4b9fd68e34596ad053115dcc9d746527",
    "Fig6_coverage_width.csv": "10c4a4b625f347a71c02fd4573812d7cb72f42a07403e4e918300ed2e876ad7b",
    "Fig6_conditional.csv": "b2ac8eaff8ae56898d34a8c282e8b39b202641786f93b7fcdd0e9d2e50febd0d",
    "Graphical_Abstract_risk.csv": "39de560cb3e5b4e7dfc6415dddd7df9283e4f62c6f3d3f2b1ce1c8d7a69be5d8",
    "Fig6_sim_coverage_false_hard.csv": "8c6cddc441e3e3b914a9f20f8c959ab4caf8eed53e2f3393e976c27de9e4e1f4",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(x):
    if x in ("NA", ""):
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x


def same(a, b, atol=0):
    if atol:
        assert math.isclose(a, b, rel_tol=0, abs_tol=atol), (a, b)
    else:
        assert a == b, (a, b)


def indexed(rows, *keys):
    result = {tuple(row[k] for k in keys): row for row in rows}
    assert len(rows) == len(result)
    return result


class Freeze:
    def __init__(self, plot_data=ROOT / "inputs"):
        self.inputs, self.counts = {}, Counter()
        self.used = set()
        self.plot_data = Path(plot_data)
        with gzip.open(self.check(S1 / "numbers_ledger_v1.json.gz"), "rt", encoding="utf8") as ledger:
            data = json.load(ledger)
        self.L = {e["id"]: e["raw_value"] for e in data["entries"]}
        assert len(self.L) == len(data["entries"]) == data["entry_count"] == 107198
        self.rules = {
            k: self.val("Rule." + k)
            for k in ("hard_lt", "very_soft_gt", "delta_main", "nominal", "wilson_lower", "wilson_upper")
        }
        assert tuple(self.rules.values()) == (0.03, 0.10, 0.05, 0.90, 0.85, 0.95)
        self.rules["axis_weights_pct"] = [self.val(f"Rule.Q.{i}") for i in (-5, -3, 0, 3, 5)]
        assert self.rules["axis_weights_pct"] == [11, 25, 28, 25, 11]
        self.design = {
            k: self.val("Prod." + k) for k in ("n_samples", "n_boot", "grids", "total", "unmet")
        }
        assert list(self.design.values()) == [15, 100, 121, 181500, 142]
        self.observations()
        self.variation()
        self.simulations()

    def check(self, path):
        sha = digest(path)
        pins = PLOT_HASHES if path.parent == self.plot_data else REFERENCE_HASHES
        same(sha, pins[path.name])
        self.inputs[path.name] = {"sha256": sha}
        return path

    def read(self, name, n, folder=None):
        path = self.check((folder or self.plot_data) / (name + ".csv"))
        with path.open(encoding="utf8", newline="") as f:
            rows = [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]
        same(len(rows), n)
        self.inputs[path.name]["rows"] = n
        return rows

    def val(self, key):
        self.used.add(key)
        self.counts[key.split(".")[0]] += 1
        return self.L[key]

    def grade(self, sd):
        return (
            "hard"
            if sd < self.rules["hard_lt"]
            else "very soft"
            if sd > self.rules["very_soft_gt"]
            else "soft"
        )

    def observations(self):
        tables = self.read("Table1_posterior_weights_stability", 15, S2 / "tables_main")
        weights = indexed(self.read("Fig2_weights_uncertainty", 45), "sample", "weight")
        ga = indexed(self.read("Graphical_Abstract", 45), "sample", "weight")
        w3 = indexed(self.read("Fig3_width_scan", 45), "sample", "weight")
        xy = self.read("Fig2_ternary", 15)
        same(xy, self.read("Graphical_Abstract_ternary", 15))
        self.samples = [r["sample"] for r in tables]
        assert len(set(self.samples)) == 15
        self.weights, self.tops, self.trunc = {}, [], []
        for i, (t, pos) in enumerate(zip(tables, xy)):
            s = t["sample"]
            same(pos["sample"], s)
            same(pos["region"], self.val(f"Geo.{s}.basin"))
            for k in K:
                p = weights[s, k]
                fields = [
                    "mean_new",
                    "scan_sd_new",
                    "grade_new",
                    "central_mean",
                    "central_q05",
                    "central_q95",
                    "width",
                    "lo",
                    "hi",
                    "draw_lo",
                    "draw_hi",
                ]
                for col in fields:
                    same(p[col], ga[s, k][col])
                    if col in w3[s, k]:
                        same(p[col], w3[s, k][col])
                for col in fields[:6]:
                    anchor = (
                        f"Central.{s}.{k}." + col[8:]
                        if col.startswith("central_")
                        else f"T1.{s}.{k}.{col}"
                    )
                    same(p[col], self.val(anchor))
                    same(p[col], t[k + "_" + col])
                same(p["row"], i)
                m, sd = p["mean_new"], p["scan_sd_new"]
                same(pos[k], m)
                same(p["grade_new"], self.grade(sd))
                same(p["width"], p["central_q95"] - p["central_q05"])
                same(
                    [p["lo"], p["hi"], p["draw_lo"], p["draw_hi"]],
                    [m - sd, m + sd, max(m - sd, 0), min(m + sd, 1)],
                )
                if p["lo"] < 0 or p["hi"] > 1:
                    self.trunc.append([s, k, p["lo"], p["draw_lo"]])
                self.weights[s, k] = {c: p[c] for c in fields}
            same(sum(pos[k] for k in K), 1, 2e-13)
            same(pos["x"], pos["S2"] + pos["S3"] / 2, 2e-15)
            same(pos["y"], math.sqrt(3) * pos["S3"] / 2, 2e-15)
            self.tops.append(dict(pos, z=self.weights[s, "S3"]["scan_sd_new"]))
        assert len(self.trunc) == 1 and self.trunc[0][:2] == ["R31370-S12652", "S3"]
        self.hard = {}
        for k in K:
            n = sum(self.weights[s, k]["grade_new"] == "hard" for s in self.samples)
            same(n, self.val(f"Grade.new.{k}.hard"))
            self.hard[k] = n
        same(list(self.hard.values()), [4, 2, 6])

    def variation(self):
        self.var = self.read("Fig3_variance_decomposition", 15)
        original = indexed(self.read("variance", 15, S1 / "inputs"), "sample")
        for s, r in zip(self.samples, self.var):
            same(s, r["sample"])
            for c, v in original[s,].items():
                if c != "sample":
                    same(r[c], v)
                    same(v, self.val(f"Var.{s}.{c}"))
            same(r["between"], r["bootstrap"] + r["prior"], 2e-13)
            same(r["between"], sum(self.weights[s, k]["scan_sd_new"] ** 2 for k in K), 2e-13)
            same(r["total"], r["within"] + r["between"], 2e-13)
            for col in ("between", "total"):
                same(r["prior_" + col], r["prior"] / r[col], 2e-13)
                same(r["prior_" + col + "_pct"], 100 * r["prior_" + col])
        self.medians = []
        for col in ("prior_between", "prior_total"):
            median = statistics.median(r[col] for r in self.var)
            same(median, self.val("Summary.median_" + col))
            self.medians.append(median * 100)

        grid = self.read("FigS3_independent_shift_response_surface", 375)
        nodes = indexed(grid, "sample", "u1_shift", "u2_shift")
        st = indexed(
            self.read("TableS5_shift_and_coupled_grid_grades", 15, S2 / "tables_supp"), "sample"
        )
        self.levels = [-0.10, -0.05, 0.0, 0.05, 0.10]
        self.response = {s: [] for s in ("05FW007", "R31370-S12652")}
        self.limit = max(abs(r["delta_d"]) for r in grid)
        for s in self.samples:
            origin = nodes[s, 0.0, 0.0]["d"]
            for y in self.levels:
                for x in self.levels:
                    r = nodes[s, x, y]
                    key = "Surface." + s + "." + ".".join(str(v).replace(".", "p") for v in [x, y])
                    for c in (
                        "u1_shift",
                        "u2_shift",
                        "prior_gap_Ma",
                        *(f"boot100_w_{k}_mean" for k in K),
                    ):
                        same(r[c], self.val(key + "." + c))
                    same(
                        r["prior_gap_Ma"],
                        self.val("Rule.REF_MU.S2") * (1 + y) - self.val("Rule.REF_MU.S1") * (1 + x),
                        1e-12,
                    )
                    d = (r["boot100_w_S1_mean"] - r["boot100_w_S2_mean"]) / math.sqrt(2)
                    same(r["d"], d, 2e-15)
                    same(r["delta_d"], d - origin, 2e-15)
                    same(r["coupled"], x == y)
                    same(r["inward"], x == 0.10 and y == -0.10)
                    if s in self.response:
                        self.response[s].append(r)
            corner = nodes[s, 0.1, -0.1]
            same(corner["prior_gap_Ma"], 109)
            same(corner["delta_d"], st[s,]["inward_109Ma_dd_mean"], 2.1e-6)
            for c in (
                "inward_109Ma_dd_mean",
                "inward_109Ma_dW1_mean",
                "inward_109Ma_dW2_mean",
                "inward_max_abs_dW_ge_0p03",
            ):
                same(st[s,][c], self.val(f"Shift.{s}.{c}"))
        same([s for s in self.samples if st[s,]["inward_max_abs_dW_ge_0p03"]], ["05FW007"])
        self.corner = {
            s: {k: v for k, v in st[s,].items() if k.startswith("inward_109Ma_")} for s in self.response
        }
        for s, grid_rows in self.response.items():
            same(len(grid_rows), 25)
            same(grid_rows[12]["delta_d"], 0)
            same(round(grid_rows[4]["delta_d"], 4), round(self.corner[s]["inward_109Ma_dd_mean"], 4))
        self.scan_comparison = {}
        for s in self.samples:
            row = st[s,]
            for k in K:
                same(row["coupled_" + k + "_sd"], self.weights[s, k]["scan_sd_new"], 2e-13)
                same(row["indep_" + k + "_grade"], self.grade(row["indep_" + k + "_sd"]))
                if self.grade(row["indep_" + k + "_sd"]) != self.weights[s, k]["grade_new"]:
                    assert s not in self.scan_comparison
                    self.scan_comparison[s] = {
                        "weight": k,
                        "coupled": row["coupled_" + k + "_sd"],
                        "independent": row["indep_" + k + "_sd"],
                    }
        same(list(self.scan_comparison), ["R31370-S12652"])
        same(self.scan_comparison["R31370-S12652"]["weight"], "S3")

    def simulations(self):
        main = indexed(
            self.read("Table3_sim_coverage_false_hard", 36, S2 / "tables_main"), "scenario", "k"
        )
        self.cv = self.read("Fig6_coverage_width", 108)
        cv = indexed(self.cv, "scenario", "k", "method")
        for r in self.cv:
            assert (r["mode"], r["grid"], r["keep"]) == ("formal", "weighted", "all")
            i, k, m = r["scenario"], r["k"], r["method"]
            for c in ("valid", "hits", "coverage", "mean_width", "n", "truth", "spectrum"):
                same(r[c], self.val(f"Cov.{i}.{k}.all.{m}.{c}"))
                same(r[c], main[i, k][c if c in ("n", "truth", "spectrum") else m + "_" + c])
            for field in ("wilson_lo", "wilson_hi"):
                if m == "pooled":
                    same(r[field], main[i, k][m + "_" + field])
                same(r[field], self.val(f"Cov.{i}.{k}.all.{m}.{field}"))
            same(r["valid"], 200)
            same(r["hits"] / 200, r["coverage"])
        self.vectors = {i: [cv[i, k, "pooled"]["truth"] for k in (1, 2, 3)] for i in range(1, 13)}
        for vec in self.vectors.values():
            same(vec, [0.48, 0.50, 0.02] if vec[2] == 0.02 else [0.24, 0.31, 0.45])
        limits = [(r["wilson_lo"], r["wilson_hi"]) for r in self.cv if r["method"] == "pooled"]
        self.wilson = Counter(
            "above"
            if lo > 0.95
            else "below"
            if hi < 0.85
            else "inside"
            if lo >= 0.85 and hi <= 0.95
            else "overlap"
            for lo, hi in limits
        )
        same(self.wilson, Counter(above=8, below=5, overlap=23, inside=0))
        self.wilson["inside"] = 0
        self.ranges = {}
        for g in ("G0", "G1"):
            vals = [r["coverage"] for r in self.cv if r["spectrum"] == g and r["method"] == "pooled"]
            same(len(vals), 18)
            self.ranges[g] = [min(vals), max(vals)]
        same(self.ranges, {"G0": [0.955, 0.995], "G1": [0.330, 0.985]})
        cond = self.read("Fig6_conditional", 12)
        ga = self.read("Graphical_Abstract_risk", 2)
        same(ga, [r for r in cond if r["scenario"] in (6, 10)])
        self.cloud = self.read("Fig6_sim_coverage_false_hard", 2400)
        points = indexed(self.cloud, "scenario", "rep")
        self.rows = {}
        for r in cond:
            i, g, n, t = (r[c] for c in ("scenario", "spectrum", "n", "truth"))
            assert (r["mode"], r["grid"], r["keep"], r["k"]) == ("formal", "weighted", "all", 3)
            subset = [points[i, b] for b in range(200)]
            for p in subset:
                assert (p["mode"], p["grid"], p["keep"], p["k"], p["spectrum"], p["n"], p["truth"]) == (
                    "formal",
                    "weighted",
                    "all",
                    3,
                    g,
                    n,
                    t,
                )
                for c in ("sd", "error", "grade", "pooled_hit"):
                    same(p[c], self.val(f"Point.{i}.{p['rep']}.3.all.{c}"))
                e = p["mean"] - t
                same(e, p["error"], 2e-15)
                same(abs(e), p["abs_error"], 2e-15)
                same(self.grade(p["sd"]), p["grade"])
                same(p["is_hard"], p["sd"] < self.rules["hard_lt"])
                same(p["false_hard"], p["is_hard"] and abs(e) > self.rules["delta_main"])
                for m in METHODS:
                    a, b = p[m + "_lo"], p[m + "_hi"]
                    same(a <= t <= b, p[m + "_hit"])
                    same(b - a, p[m + "_width"], 2e-14)
            for m in METHODS:
                same(sum(p[m + "_hit"] for p in subset), cv[i, 3, m]["hits"])
                same(statistics.mean(p[m + "_width"] for p in subset), cv[i, 3, m]["mean_width"], 2e-13)
            h = [p for p in subset if p["is_hard"]]
            f = [p for p in h if p["false_hard"]]
            high = sum(
                p["error"] > self.rules["delta_main"] and p["pooled_lo"] > t and not p["pooled_hit"]
                for p in f
            )
            stats = {
                "n": n,
                "spectrum": g,
                "truth": t,
                "hard": len(h),
                "false_hard": len(f),
                "conditional": len(f) / len(h) if h else None,
                "delta": self.rules["delta_main"],
            }
            for c, v in stats.items():
                same(v, r[c])
                same(v, self.val(f"Risk.{i}.3.all.0p05.{c}"))
                same(v, main[i, 3][c])
            same(high, main[i, 3]["false_high_miss"])
            same(r["coverage"], cv[i, 3, "pooled"]["coverage"])
            self.rows[g, t, n] = dict(
                stats,
                scenario=i,
                positive_false_hard_high_miss=high,
                hits=cv[i, 3, "pooled"]["hits"],
                coverage=r["coverage"],
                valid=200,
                positive_hard_hits=sum(p["error"] > 0 and p["pooled_hit"] for p in h),
            )
        for n, f, h, hits, pos in [(91, 80, 168, 85, 85), (111, 111, 195, 66, 65)]:
            a = self.rows["G1", 0.02, n]
            same(
                [
                    a[c]
                    for c in (
                        "false_hard",
                        "hard",
                        "hits",
                        "positive_hard_hits",
                        "positive_false_hard_high_miss",
                    )
                ],
                [f, h, hits, pos, f],
            )
        assert all(a["conditional"] is None for a in self.rows.values() if a["truth"] == 0.45)

    def evidence(self):
        point_columns = [
            "scenario",
            "rep",
            "n",
            "spectrum",
            "truth",
            "mean",
            "sd",
            "error",
            "abs_error",
            "pooled_lo",
            "pooled_hi",
            "pooled_hit",
            "is_hard",
            "false_hard",
        ]
        return {
            "status": "PASS",
            "inputs": self.inputs,
            "verification": {
                "input_check": "SHA-256 pins in frozen.py for all inputs. Each series is checked against released tables, ledger fields and formulas.",
                "unique_ledger_ids_read": len(self.used),
                "ledger_lookups_by_family": dict(self.counts),
                "comparisons": [
                    "Exact parsed equality for direct ledger and table fields. Derived quantities use absolute tolerance <= 2e-13 except prior gaps (1e-12 Ma) and the separately rounded inward contrast (2.1e-6).",
                    "45 Table 1 rows by weight, all grades from unrounded population SD, central means and quantiles. All 15 ternary triples sum to one.",
                    "15 variance traces checked against variance.csv, Var and the sum of three squared SDs. Both median shares recomputed.",
                    "375 independent settings checked against Surface and the contrast formula. All 15 inward corners compared with Table S5. All 25 nodes per displayed sample drawn. Coupled and independent S3 grade change checked against Table S5.",
                    "108 method cells vs Cov and Table 3. Wilson endpoints for all 108 checked against Cov, pooled limits also checked against Table 3. All 2400 distinct formal S3 rows vs Point for SD, grade, error and pooled hit. Means and endpoints are from the plot export. All S3 hits, widths and conditional counts independently recomputed and compared to the aggregates.",
                    "The interval test is separate from the point tolerance. Scenarios 06/10 have 80/80 and 111/111 positive false-hard errors with pooled lower limit above truth. No conditional rate assigned to zero denominators.",
                ],
                "scope": "Frozen exported arrays and tabulated summaries only. Linear interpolation only for Fig3d graphic facets and contours. No new draws, refits, simulated settings, smoothing or extrapolation.",
            },
            "rules": self.rules,
            "observed_design": self.design,
            "plotted": {
                "Fig2_and_GA": {
                    "orthographic_base": "x = S2 + S3/2, y = sqrt(3)*S3/2, z = S3 scan SD",
                    "simplex": self.tops,
                    "hard_counts": self.hard,
                    "display_truncation_sample_weight_raw_drawn": self.trunc,
                },
                "Fig2b_Fig3a_GA": [dict(sample=s, weight=k, **r) for (s, k), r in self.weights.items()],
                "Fig3bc": {"traces_and_shares": self.var, "median_percent_between_total": self.medians},
                "Fig3d": {
                    "nodes": self.response,
                    "corner_summary": self.corner,
                    "changed_grades": self.scan_comparison,
                    "colour_abs_limit": self.limit,
                    "colour": "Symmetric logarithmic, linear within +/-0.002. Linear height.",
                    "floor_contours": [-0.10, -0.05, 0, 0.05, 0.10],
                    "formula": "d = (boot100_w_S1_mean - boot100_w_S2_mean)/sqrt(2), delta_d = d - d(0,0). Facets join adjacent nodes for display only.",
                },
                "Fig6_vectors": self.vectors,
                "Fig6_pooled_ranges": self.ranges,
                "Fig6_pooled_Wilson_classification": dict(self.wilson),
                "Fig6a": [
                    {
                        c: r[c]
                        for c in (
                            "scenario",
                            "n",
                            "spectrum",
                            "truth",
                            "k",
                            "method",
                            "hits",
                            "valid",
                            "coverage",
                            "mean_width",
                            "wilson_lo",
                            "wilson_hi",
                        )
                    }
                    for r in self.cv
                ],
                "Fig6_and_GA_S3": list(self.rows.values()),
                "Fig6b": {
                    "columns": point_columns,
                    "rows": [[r[c] for c in point_columns] for r in self.cloud],
                },
            },
        }
