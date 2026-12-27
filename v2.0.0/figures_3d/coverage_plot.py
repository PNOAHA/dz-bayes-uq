"""Fig. 6. Preserve the full width comparison and all formal S3 replicates."""

from frozen import METHODS, K
from plate import (
    BLUE,
    GREEN,
    GRID,
    INK,
    LIGHT,
    MARKS,
    ORANGE,
    SLATE,
    WARM,
    Plate,
    projector,
)

COUNTS = (31, 91, 111)
GENERATORS = ("G0", "G1")
TRUTHS = (0.02, 0.45)
BAND = "#DCEDE9"


TURN, ELEVATION = 20, 32


def design_view(p, d):
    """Parallel views of six categorical slots per generator. No surface fit."""
    p.title(7, 12, "a", "Empirical coverage of nominal 90% intervals")
    p.text(507, 12, "200 mixtures per scenario", 8.4, "right", SLATE)
    p.text(9, 33, "Pooled S3 coverage", 9, bold=True)
    p.line((119, 33), (132, 33), SLATE, 0.9, "--")
    p.text(137, 33, "90% target")
    p.box(199, 30, 12, 6, BAND)
    p.text(216, 33, "0.85–0.95")
    p.line((276, 37), (276, 29), INK, 0.8)
    for y in (37, 29):
        p.line((273, y), (279, y), INK, 0.8)
    p.text(282, 33, "95% Wilson", 8)
    p.line((346, 25), (346, 213))
    for off, g, c, m, label in (
        (0, "G0", BLUE, "o", "Matched spectra"),
        (171, "G1", ORANGE, "D", "Joint mismatch"),
    ):
        p.mark((off + 28, 52), m, c, 5.8)
        p.text(off + 36, 52, g + "   " + label, 8.8, bold=True, color=c)
        q = projector((off + 30, 141), TURN, ELEVATION, [36.2, 48, 67])
        p.poly([q(0, 0), q(3, 0), q(3, 1), q(0, 1)], LIGHT, GRID, 0.6)
        for j in range(3):
            p.line(q(j + 0.5, 0), q(j + 0.5, 1), GRID, 0.55)
        for depth in (1, 0):
            truth = TRUTHS[depth]
            p.poly(
                [q(0, depth, 0.85), q(3, depth, 0.85), q(3, depth, 0.95), q(0, depth, 0.95)], BAND, z=2
            )
            for h in (0, 0.5, 0.9):
                p.line(
                    q(0, depth, h),
                    q(3, depth, h),
                    SLATE if h == 0.9 else GRID,
                    0.74 if h == 0.9 else 0.48,
                    "--" if h == 0.9 else "-",
                    3,
                )
            p.line(q(0, depth), q(0, depth, 1), SLATE, 0.65)
            p.text(*(q(3, depth) + [3, 0]), f"{truth:.2f}", 8, "left", SLATE)
            for j, n in enumerate(COUNTS):
                r = d.rows[g, truth, n]
                t = next(
                    t
                    for t in d.cv
                    if t["scenario"] == r["scenario"] and t["method"] == "pooled" and t["k"] == 3
                )
                a, b = q(j + 0.5, depth), q(j + 0.5, depth, r["coverage"])
                p.line(a, b, "white", 3.4, z=4)
                p.line(a, b, c, 1.5, z=5)
                p.mark(a, "o", "white", 3.1, c, 0.85, 6)
                lo, hi = (q(j + 0.5, depth, t[field]) for field in ("wilson_lo", "wilson_hi"))
                p.line(lo, hi, INK, 0.85, z=7)
                for u in (lo, hi):
                    p.line(u + [-3.6, 0], u + [3.6, 0], INK, 0.8, z=7)
                p.mark(b, m, c, 4.1, "white", 0.5, 8)
        for z in (0, 0.5, 0.9):
            a = q(0, 0, z)
            p.line(a + [-2, 0], a, SLATE, 0.7)
            p.text(*(a + [-4, 0]), f"{z:g}", 8, "right")
        for j in range(len(COUNTS)):
            a = q(j + 0.5, 0)
            p.line(a + [0, 3], (a[0], 165), GRID, 0.55, ":")
        xs = [off + 21] + [q(j + 0.5, 0)[0] for j in range(3)]
        for x, t in zip(xs, ["True S3", *map(str, COUNTS)]):
            p.text(x, 173, t, 8, "center", bold=t!="True S3")
        p.line((off + 5, 180), (off + 156, 180), GRID)
        for i, t in enumerate(TRUTHS):
            y = 189 + 15 * i
            if i == 0:
                p.box(off + 5, y - 7, 151, 14, LIGHT)
            p.text(xs[0], y, f"{t:.2f}", 8.4, "center")
            for x, n in zip(xs[1:], COUNTS):
                v = d.rows[g, t, n]["coverage"]
                p.text(x, y, f"{v:.3f}", 8.4, "center", ORANGE if v < 0.5 else INK, v < 0.5)

    p.text(428, 33, "Errors among hard S3 grades", 8.35, "center", bold=True)
    p.text(428, 53, "True S3 = 0.02", 8.7, "center")
    p.text(428, 68, "|error| > 0.05 and s < 0.03", 8.4, "center")
    for x, t, c in [(370, "n", INK), (412, "G0", BLUE), (472, "G1", ORANGE)]:
        p.text(x, 90, t, 8.6, "center", c, True)
    p.line((355, 98), (505, 98))
    for j, n in enumerate(COUNTS):
        y = 109 + 19 * j
        if not j % 2:
            p.box(355, y - 9.5, 150, 19, LIGHT)
        p.text(370, y, str(n), 8.6, "center")
        for x, g in zip((412, 472), GENERATORS):
            r = d.rows[g, 0.02, n]
            emph = g == "G1" and j > 0
            p.text(x, y, f"{r['false_hard']}/{r['hard']}", 8.7, "center", ORANGE if emph else INK, emph)
    p.text(428, 170, "n = number of grains", 8.1, "center", SLATE)
    p.text(428, 189, "True S3 = 0.45, no hard grades", 8.2, "center")
    p.text(428, 204, "Conditional rate undefined", 8.1, "center", SLATE)


def tradeoff(p, d):
    p.line((7, 219), (509, 219), SLATE, 0.6)
    for x, t, c, m in zip(
        [33, 101, 181], ["Central", "Bootstrap", "Pooled"], [INK, BLUE, ORANGE], MARKS
    ):
        p.key(x, 233, t, c, m)
    p.line((241, 233), (254, 233), SLATE, 0.95, "--")
    p.text(259, 233, "90% target")
    p.box(327, 230, 11, 6, BAND)
    p.text(343, 233, "0.85–0.95")
    p.mark((412, 233), "o", "white", 7, GREEN, 1)
    p.text(420, 233, "Low S3 pairs")
    p.text(11, 320, "Empirical coverage", 9, "center", angle=90)
    for i, g in enumerate(GENERATORS):
        for j, k in enumerate(K):
            x, y = 49 + j * 157, 256 + i * 79
            p.text(x + 69, y - 10, g + "   ·   " + k, 9, "center", bold=True)
            a = p.axes(x, y, 138, 58)
            a.set(xlim=(0, 0.48), ylim=(-0.04, 1.06), xticks=[0, 0.2, 0.4], yticks=[0, 0.5, 0.9])
            a.tick_params(labelbottom=i == 1, labelleft=j == 0)
            a.axhspan(0.85, 0.95, color=BAND, lw=0)
            a.axhline(0.9, color=SLATE, lw=0.75, ls="--")
            for idx in range(1, 13):
                sub = {
                    r["method"]: r
                    for r in d.cv
                    if r["scenario"] == idx and r["spectrum"] == g and r["k"] == j + 1
                }
                if not sub:
                    continue
                points = [(sub[m]["mean_width"], sub[m]["coverage"]) for m in METHODS]
                emph = k == "S3" and sub["pooled"]["truth"] == 0.02 and sub["pooled"]["n"] > 31
                a.plot(
                    *zip(*points),
                    color=GREEN if emph else "#9EB0BC",
                    lw=1.15 if emph else 0.68,
                    ls=":" if emph else "-",
                    zorder=1.6,
                )
                for (w, c), marker, col in zip(points, MARKS, [INK, BLUE, ORANGE]):
                    a.plot(w, c, marker, ms=4.2, mfc=col, mec="white", mew=0.52)
                if emph:
                    a.plot(
                        *points[-1],
                        "o",
                        ms=7.4,
                        mfc="none",
                        mec=GREEN,
                        mew=0.85,
                        zorder=4,
                        clip_on=False,
                    )
    p.text(275, 415, "Mean interval width (weight)", 8.7, "center")


def clouds(p, d):
    shown = 0
    p.line((7, 426), (509, 426), SLATE, 0.6)
    p.title(7, 439, "b", "Absolute S3 error and dispersion across fits")
    p.key(18, 455, "Positive", INK, "^")
    p.key(92, 455, "Negative", BLUE, "v")
    for x, fill, label in [(164, False, "Hit"), (219, True, "Miss")]:
        for dx, m, c in [(-4, "^", INK), (4, "v", BLUE)]:
            p.mark((x + dx, 455), m, ORANGE if fill else "white", 5, "#792F08" if fill else c, 0.7)
        p.text(x + 11, 455, label)
    p.box(277, 451, 13, 7, WARM)
    p.text(295, 455, "Scan SD < 0.03 and |error| > 0.05")
    p.text(8, 554, "Absolute S3 error", 9, "center", angle=90)
    for i, (g, t) in enumerate((g, t) for g in GENERATORS for t in TRUTHS):
        y = 478 + 44 * i
        p.text(60, y + 12, g, 8.5, "right", bold=True)
        p.text(60, y + 24, f"S3={t:.2f}", 8, "right")
        for j, n in enumerate(COUNTS):
            x = 86 + j * 144
            if i == 0:
                p.text(x + 63, y - 10, f"n = {n}", 8.5, "center", bold=True)
            a = p.axes(x, y, 126, 37)
            a.set(
                xlim=(-0.003, 0.103),
                ylim=(-0.012, 0.235),
                xticks=[0, 0.03, 0.06, 0.10],
                xticklabels=["0", "0.03", "0.06", "0.10"],
                yticks=[0, 0.1, 0.2],
                yticklabels=["0", "0.1", "0.2"],
            )
            a.tick_params(labelbottom=i == 3, labelleft=j == 0, pad=2, length=2.2)
            a.fill_between([0, 0.03], 0.05, 0.235, color=WARM, lw=0)
            a.axhline(0.05, c=SLATE, lw=0.8, ls="--")
            a.axvline(0.03, c=SLATE, lw=0.82, ls=":")
            r = d.rows[g, t, n]
            pts = [u for u in d.cloud if u["scenario"] == r["scenario"]]
            assert len(pts) == 200
            for hit in [1, 0]:
                for positive, marker, clr in [(True, "^", INK), (False, "v", BLUE)]:
                    group = [u for u in pts if (u["error"] >= 0) == positive and u["pooled_hit"] == hit]
                    shown += len(group)
                    a.scatter(
                        [u["sd"] for u in group],
                        [u["abs_error"] for u in group],
                        marker=marker,
                        s=6.4 if hit else 7.8,
                        ec=clr if hit else "#792F08",
                        fc="none" if hit else ORANGE,
                        linewidths=0.4,
                        alpha=0.7,
                        zorder=3,
                    )
            if g == "G1" and t == 0.02 and n > 31:
                a.text(
                    0.98,
                    0.84,
                    f"{r['conditional']:.2%} ({r['false_hard']}/{r['hard']})",
                    transform=a.transAxes,
                    ha="right",
                    va="center",
                    color=ORANGE,
                    weight="bold",
                    size=8,
                )
    assert shown == len(d.cloud) == 2400
    p.geometry.update(S3_replicates=shown, pooled_stems=len(d.rows))
    p.text(293, 667, "S3 scan SD", 8.8, "center")


def figure6(d):
    p = Plate(680)
    assert all(u["error"] != 0 for u in d.cloud)
    design_view(p, d)
    tradeoff(p, d)
    clouds(p, d)
    return p
