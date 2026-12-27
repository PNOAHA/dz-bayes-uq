"""Fig. 2 and graphical abstract. Heights start at the unshifted simplex points."""

from frozen import K

import math

import numpy as np
from plate import BLUE, GRADE, INK, LIGHT, ORANGE, SLATE, Plate, projector

VERTICES = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2]])
TURN, ELEVATION = -16, 36


def base(p, project, plan=False):
    a, b, c = [project(*v) for v in VERTICES]
    p.poly([a, b, c], "#F1F6F8")
    for f in (0.2, 0.4, 0.6, 0.8):
        for v, u, w in ((a, b, c), (b, c, a), (c, a, b)):
            p.line(v * f + u * (1 - f), v * f + w * (1 - f), "#BBCED7", 0.48)
        if plan:
            # On AB the printed value is S2 (parallel AC), on BC it is S3 (parallel AB).
            for anchor, vector in ((a*(1-f)+b*f, a-c), (b*(1-f)+c*f, b-a)):
                p.line(anchor, anchor + 3.5*vector/np.linalg.norm(vector), SLATE, 0.8)
            p.text(*(a * (1 - f) + b * f + [0, 9]), f"{f:.1f}", 8, "center", SLATE)
            p.text(*(b * (1 - f) + c * f + [6, 0]), f"{f:.1f}", 8, "left", SLATE)
    for v, u in ((a, b), (b, c), (c, a)):
        p.line(v, u, SLATE, 0.85)
    p.text(*(a + [-2, 10]), "S1", 9, "right", bold=True)
    p.text(*(b + ([4, 5] if plan else [4, 8])), "S2", 9, "center" if not plan else "left", bold=True)
    p.text(*(c + ([0, -9] if plan else [-6, -3])), "S3", 9, "center" if plan else "right", bold=True)


def point(p, d, r, pos, compact=False):
    grade = d.grade(r["z"])
    color, shape = GRADE[grade]
    m = shape if compact else ("s" if r["region"] == "NCC_north_margin" else "o")
    p.mark(pos, m, color, 5.2 if compact else 6.1)
    if grade == "soft" and not compact:
        p.mark(pos, m, "white", 2.55, "white", 0, 9)


def leader(p, pt, end, label, align="left"):
    sign = 1 if align == "left" else -1
    p.line(pt, end, SLATE, 0.62, z=6)
    p.text(end[0] + 3 * sign, end[1], label, 8, align)


def raised(p, d, x, y, scale=1, compact=False):
    proj = projector((x, y), TURN, ELEVATION, np.array([222, 222, 1340]) * scale)
    base(p, proj)
    p.line(proj(0, 0), proj(0, 0, 0.09), SLATE, 0.8)
    for v in (0, 0.03, 0.06, 0.09):
        q = proj(0, 0, v)
        p.line(q + [-3, 0], q, SLATE, 0.75)
        p.text(*(q + [-5, 0]), f"{v:.2f}" if v else "0", 8, "right", SLATE)
    p.text(*(proj(0, 0, 0.09) + [0, -11]), "SD" if compact else "S3 SD", 8.6, "center", bold=True)
    tips = {}
    for r in d.tops:
        foot, tip = (proj(r["x"], r["y"], z) for z in (0, r["z"]))
        c = GRADE[d.grade(r["z"])][0]
        p.line(foot, tip, "white", 2.6, z=3)
        p.line(foot, tip, c, 1.35, z=4)
        p.mark(foot, "o", "white", 3.2, c, 0.8, 5)
        point(p, d, r, tip, compact)
        tips[r["sample"]] = tip
    pair = [tips[k] for k in ("R31354-S12519", "R31370-S12654")]
    from matplotlib.patches import Ellipse
    span = np.linalg.norm(pair[0]-pair[1])
    p.paper.add_patch(Ellipse(np.mean(pair,axis=0), 10.5 if compact else 12.5, span + (10 if compact else 12), linewidth=.72, facecolor="none", edgecolor=SLATE, zorder=11))
    if not compact:
        for sample, end, align in [
            ("R31370-S12653", (392, 82), "left"),
            ("05FW007", (430, 105), "left"),
            ("SL0932", (322, 96), "right"),
        ]:
            z = d.weights[sample, "S3"]["scan_sd_new"]
            leader(p, tips[sample], end, sample + "  " + f"{z:.3f}", align)
    coords = list(tips.values())
    gap = min(np.linalg.norm(a - b) for j, a in enumerate(coords) for b in coords[:j])
    assert gap > (5.2 if compact else 6.1)
    return float(gap)


def plan_view(p, d):
    def proj(x, y):
        return np.array([23 + 196 * x, 251 - 196 * y])

    base(p, proj, True)
    labels = {"SL0932": (96, 100), "R31370-S12653": (77, 141), "SL0931": (62, 174)}
    pair = []
    for r in d.tops:
        pos = proj(r["x"], r["y"])
        point(p, d, r, pos)
        s = r["sample"]
        if s == "05FW008":
            p.text(27, 201, s, 8, "center")
            p.line(pos, (27, 208), SLATE, 0.62, z=6)
        if s in labels:
            leader(p, pos, labels[s], s, "right")
        if s in ("R31354-S12519", "R31370-S12654"):
            pair.append(pos)
    # A single leader identifies both means at their actual positions.
    xy = np.mean(pair, axis=0)
    p.mark(xy, "o", "none", 11, SLATE, 0.6, 10)
    p.line(xy + [1, -5.5], (89, 226), SLATE, 0.6)
    for i, s in enumerate(("R31354-S12519", "R31370-S12654")):
        p.text(
            89,
            208 + i * 11,
            s,
            8,
            "left",
            SLATE,
            bbox={"facecolor": "white", "alpha": 0.91, "edgecolor": "none", "pad": 0.7},
        )


def figure2(d):
    p = Plate(618)
    p.title(7, 13, "a", "Scan means and stability of the old component (S3)")
    p.key(21, 34, "Northern NCC margin", SLATE, "s")
    p.key(141, 34, "Songliao Basin", SLATE, "o")
    for x, c, label in [(286, BLUE, "Hard S3  (s < 0.03)"), (392, ORANGE, "Soft S3  (0.03 ≤ s ≤ 0.10)")]:
        for dx, m in [(-4, "s"), (4, "o")]:
            p.mark((x + dx, 34), m, c, 6.1)
            if c == ORANGE:
                p.mark((x + dx, 34), m, "white", 2.55, "white", 0, 9)
        p.text(x + 10, 34, label)
    p.text(121, 55, "Mean composition", 9.2, "center", bold=True)
    p.text(377, 55, "S3 scan SD above each mean", 9.2, "center", bold=True)
    p.line((248, 49), (248, 267))
    plan_view(p, d)
    p.geometry = {"min_tip_spacing_pt": raised(p, d, 283, 255)}
    p.line((7, 278), (509, 278), SLATE, 0.6)
    p.title(7, 295, "b", "Scan mean ± one SD and central posterior interval")
    for (label, (c, m)), x in zip(GRADE.items(), [20, 75, 128]):
        p.line((x - 7, 318), (x + 7, 318), c, 2)
        p.mark((x, 318), m, c, 5, c, 0.5)
        p.text(x + 10, 318, label.capitalize())
    p.line((211, 318), (225, 318), INK, 0.9)
    p.mark((218, 318), "o", "white", 4, INK, 0.8)
    p.text(230, 318, "Central mean and 90% interval")
    p.mark((395, 318), "<", INK, 5)
    p.text(402, 318, "Truncated at zero")
    for j, k in enumerate(K):
        x = 89 + 143 * j
        p.text(x + 65, 340, k + "   " + str(d.hard[k]) + "/15 hard", 8.8, "center", bold=True)
        a = p.axes(x, 352, 132, 224)
        a.set(
            xlim=(-0.045, 1.04),
            ylim=(14.5, -0.5),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            xticklabels=["0", "0.25", "0.50", "0.75", "1"],
            yticks=[],
        )
        a.spines["left"].set_visible(False)
        a.grid(axis="x")
        for i, s in enumerate(d.samples):
            if not j:
                ypos = 352 + 224 * (i + 0.5) / 15
                p.text(84, ypos, s, 8, "right")
                p.mark((10, ypos), "s" if d.tops[i]["region"] == "NCC_north_margin" else "o", SLATE, 4.4)
            if not i % 2:
                a.axhspan(i - 0.5, i + 0.5, color=LIGHT, lw=0, zorder=-1)
            r = d.weights[s, k]
            c, m = GRADE[r["grade_new"]]
            a.plot([r["draw_lo"], r["draw_hi"]], [i - 0.19] * 2, color=c, lw=2.2, solid_capstyle="butt")
            a.plot(r["mean_new"], i - 0.19, m, ms=4.7, color=c, mew=0.35)
            if r["lo"] < 0:
                a.plot(0, i - 0.19, "<", color=INK, ms=4.4, mew=0.35, clip_on=False)
            a.plot([r["central_q05"], r["central_q95"]], [i + 0.19] * 2, lw=0.85, c=INK)
            a.plot(r["central_mean"], i + 0.19, "o", ms=3.4, mfc="white", mec=INK, mew=0.8)
        a.axhline(3.5, c=SLATE, lw=0.65)
    p.text(296, 606, "Mixing weight", 9, "center")
    return p


def graphical(d):
    """The 45 symbol positions follow Table 1 within each weight row."""
    p = Plate(240, 600)
    p.text(10, 16, "Stable detrital-zircon mixing weights can be biased", 15, bold=True)
    p.text(
        10,
        37,
        "Bayesian analysis of 15 Jurassic–Cretaceous samples from Northeast Asia   ·   121 shape settings × 100 resamples",
        9.35,
        color=SLATE,
    )
    p.line((10, 51), (590, 51), SLATE, 0.8)
    p.text(10, 68, "Mean weights and S3 SD", 10.5, bold=True)
    p.text(203, 68, "Dispersion across fits", 10.5, bold=True)
    p.text(396, 68, "Known mixtures", 10.5, bold=True)
    p.line((190, 61), (190, 229))
    p.line((383, 61), (383, 229))
    p.geometry = {"min_tip_spacing_pt": raised(p, d, 32, 204, 0.677, True)}
    p.text(287, 85, "One column per sample", 8.6, "center", SLATE)
    for j, k in enumerate(K):
        y = 102 + 21 * j
        p.text(204, y, k, 9, bold=True)
        for i, s in enumerate(d.samples):
            c, m = GRADE[d.weights[s, k]["grade_new"]]
            p.mark((230 + 9.6 * i, y), m, c, 7, "white", 0.45)
    p.text(289, 168, f"{d.hard['S3']}/15 S3 weights are hard", 10, "center", BLUE, True)
    for i, ((label, (c, m)), limit) in enumerate(
        zip(GRADE.items(), ("s < 0.03", "0.03 ≤ s ≤ 0.10", "s > 0.10"))
    ):
        p.mark((209, 190 + 16 * i), m, c, 6.8)
        p.text(220, 190 + 16 * i, label.capitalize(), 9)
        p.text(286, 190 + 16 * i, limit, 9)
    p.text(396, 89, "Joint source mismatch (G1)", 9.5, bold=True)
    p.text(396, 106, "True S3 (old component) = 0.02", 9.4)
    p.text(396, 123, "Hard S3 estimates with |error| > 0.05", 9)
    for i, n in enumerate((91, 111)):
        r = d.rows["G1", 0.02, n]
        y = 149 + 27 * i
        p.text(396, y, f"n = {n}", 9.3)
        p.text(510, y, f"{r['conditional']:.2%}", 13, "right", ORANGE, True)
        p.text(522, y, f"({r['false_hard']}/{r['hard']})", 10, bold=True)
    p.line((396, 194), (590, 194))
    p.text(396, 208, "Every such estimate and its entire", 9.4)
    p.text(396, 223, "90% pooled interval lay above truth.", 9.4)
    p.text(96, 229, "Stem length = S3 scan SD (s)", 8.8, "center", SLATE)
    return p
