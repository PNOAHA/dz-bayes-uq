"""Fig. 3. Aligned measurements and two independent-centre tests from Fig. S3.

The same 32 linear triangles define each surface and its floor projection.
No smoothing, additional sample locations or fitted model enter this display.
"""

from frozen import K

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
from matplotlib.ticker import NullLocator
from matplotlib.tri import Triangulation
from plate import (
    BLUE,
    COLORS,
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

CM = mpl.colors.LinearSegmentedColormap.from_list(
    "signed", ["#00365B", "#509CC5", "#F7F7F2", "#EDA34B", "#A73A0B"]
)
TURN, ELEVATION = 35, 28
FLOOR, TOP = -0.38, 0.22
SIDE = 136
TRIS = np.array([tri for i in range(20) if i % 5 != 4 for tri in ((i, i + 1, i + 6), (i, i + 6, i + 5))])
LEVELS = (-0.10, -0.05, 0, 0.05, 0.10)


def decomposition(p, d):
    """One sample register across all five axes, with a common spacing of 12.0 pt."""
    top, step = 57, 12.0
    height = step * len(d.samples)

    def rows(x, w):
        a = p.axes(x, top, w, height)
        a.set(ylim=(14.5, -0.5), yticks=[])
        a.spines["left"].set_visible(False)
        a.grid(axis="x")
        a.patch.set_alpha(0)
        return a

    p.title(7, 13, "a", "Interval width and scan SD")
    p.title(250, 13, "b", "Variance trace")
    p.title(384, 13, "c", "Shape share (%)")
    for i, s in enumerate(d.samples):
        if i < 2 or i % 2 == 0:
            p.box(6, top + i * step, 502, step, WARM if i < 2 else LIGHT)
        p.text(77, top + (i + 0.5) * step, s, 8, "right", bold=i < 2)
    for j, k in enumerate(K):
        p.key(101 + 48 * j, 32, k, COLORS[j], MARKS[j])
    p.text(43, 51, "Sample", 8.5, "center", bold=True)
    for j, (key, title, x, lim) in enumerate(
        [("width", "Central 90% width", 84, 0.375), ("scan_sd_new", "Scan SD", 173, 0.28)]
    ):
        p.text(x + 36, 51, title, 8.5, "center", bold=True)
        a = rows(x, 72)
        ticks = [0, 0.1, 0.2, 0.3][: 4 - j]
        a.set(xlim=(0, lim), xticks=ticks, xticklabels=["0" if not t else str(t) for t in ticks])
        for q, k in enumerate(K):
            a.scatter(
                [d.weights[s, k][key] for s in d.samples],
                np.arange(15) + (q - 1) * 0.307,
                marker=MARKS[q],
                c=COLORS[q],
                s=16.8,
                ec="white",
                lw=0.4,
                clip_on=False,
            )
    p.text(164, 264, "Mixing weight", 8.6, "center")
    a = rows(261, 102)
    left = np.zeros(15)
    for x, y, key, label, c, hatch in [
        (261, 32, "within", "Within", "#AFC4CE", ""),
        (261, 51, "bootstrap", "Bootstrap", BLUE, "//"),
        (316, 32, "prior", "Shape", ORANGE, ".."),
    ]:
        p.box(x, y - 3, 9, 6, c)
        if hatch:
            p.paper.patches[-1].set(edgecolor="white", hatch=hatch, lw=0.35)
        p.text(x + 12, y, label)
        v = np.array([r[key] for r in d.var])
        a.barh(np.arange(15), v, left=left, height=0.62, fc=c, ec="white", lw=0.36, hatch=hatch)
        left += v
    assert np.allclose(left, [r["total"] for r in d.var], rtol=0, atol=2e-13)
    a.set(xlim=(0, 0.14), xticks=[0, 0.04, 0.08, 0.12], xticklabels=["0", "0.04", "0.08", "0.12"])
    p.text(312, 264, "Variance (weight²)", 8.5, "center")
    p.line((410, 32), (424, 32), SLATE, 0.85, "--")
    p.text(430, 32, "Median", 8.4)
    for j, name in enumerate(("between", "total")):
        x = 381 + 70 * j
        p.text(x + 26, 51, ("Between", "Total")[j], 8.5, "center", bold=True)
        a = rows(x, 51)
        a.set_xscale("log")
        a.set(xlim=(1e-5, 100), xticks=[1e-4, 0.1, 100], xticklabels=["10⁻⁴", "0.1", "100"])
        a.xaxis.set_minor_locator(NullLocator())
        a.axvline(d.medians[j], ls="--", lw=0.85, c=SLATE)
        a.scatter(
            [r["prior_" + name + "_pct"] for r in d.var],
            np.arange(15),
            c=COLORS[j],
            marker=("D", "o")[j],
            s=20,
            ec="white",
            lw=0.5,
            zorder=3,
        )
        p.text(x + 26, 264, f"{d.medians[j]:.3f}%", 8.3, "center", bold=True)
    p.line((7, 275), (509, 275), SLATE, 0.6)


def mesh(points):
    # An affine projection of a linear facet preserves interpolation. Check
    # handedness and separation in page coordinates before drawing any nodes.
    xy = np.array(points)
    a, b, c = xy[TRIS].transpose(1, 0, 2)
    u, v = b - a, c - a
    assert np.all(u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1] < 0), "Folded projection"
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    assert distance[np.triu_indices(25, 1)].min() > 12
    return Triangulation(*xy.T, triangles=TRIS.copy())


def oblique(p, x, z, norm):
    """Matplotlib azimuth -55 degrees, elevation 28 degrees, parallel rays."""
    project = projector((x + 21, 402), TURN, ELEVATION, [SIDE, SIDE, SIDE * 0.75 / (TOP - FLOOR)])

    def q(i, j, h=FLOOR):
        return project(i / 4, j / 4, h)

    floor = [q(k % 5, k // 5) for k in range(25)]
    nodes = [q(k % 5, k // 5, h) for k, h in enumerate(z)]
    p.poly([floor[i] for i in [0, 4, 24, 20]], "#F0F5F7")
    for idx in (0,24):
        p.line(floor[4],floor[idx],SLATE,.65)
        p.line(floor[20],floor[idx],"#8199A6",.8,(0,(1.1,2)),8.3)
    for i in (1, 2, 3):
        p.line(q(i, 0), q(i, 4), GRID, 0.4)
        p.line(q(0, i), q(4, i), GRID, 0.4)
    for i, j in [(0, 0), (0, 4), (4, 4)]:
        p.line(q(i, j), q(i, j, 0 if i == 0 else TOP), GRID, 0.55)
    for level in (-0.2, 0, 0.2):
        a, b, c = q(0, 0, level), q(0, 4, level), q(4, 4, level)
        for v, w in ((a, b), (b, c)) if level <= 0 else ():
            p.line(v, w, "#9BB2C0" if not level else GRID, 0.55, ":" if not level else "-")
        p.line(c, c + [3, 0], SLATE)
        p.text(*(c + [5, 0]), "0" if not level else ("+" if level > 0 else "−") + "0.2", 8)
    p.text(*(q(4, 4, 0.2) + [9, -12]), "Δd", 9, "center", bold=True)
    levels = [v for v in LEVELS if min(z) < v < max(z)]
    p.paper.tricontour(
        mesh(floor),
        z,
        levels=levels,
        colors=[INK if h == 0 else CM(norm(h)) for h in levels],
        linewidths=[1.25 if h == 0 else 0.85 for h in levels],
        linestyles=["dashed" if h < 0 else "solid" for h in levels],
        zorder=3,
    )
    p.line(floor[0], floor[24], SLATE, 0.8, "--", 4)
    p.line(floor[4], nodes[4], SLATE, 0.65, ":", 4)
    p.mark(floor[4], "s", "white", 6.6, INK, 1, 5)
    p.mark(floor[12], "o", "white", 5.5, INK, 1, 5)
    # Use a common signed scale for the exact nodes and both views. Narrow
    # contour bands are drawn in vector form, using only the tested mesh.
    tri = mesh(nodes)
    bounds = np.asarray(norm.inverse(np.linspace(0, 1, 65)))
    bounds[0], bounds[-1] = norm.vmin, norm.vmax
    field = p.paper.tricontourf(tri, z, levels=bounds, cmap=CM, norm=norm, zorder=6)
    field.set_edgecolor("face")
    field.set_linewidth(0.28)
    for i in range(5):
        p.paper.plot(*np.array(nodes[5 * i : 5 * i + 5]).T, c="white", lw=0.55, zorder=7, alpha=0.82)
        p.paper.plot(*np.array(nodes[i::5]).T, c="white", lw=0.55, zorder=7, alpha=0.82)
    p.paper.tricontour(tri, z, levels=[0], colors=[INK], linewidths=0.92, zorder=8)
    p.paper.plot(
        *np.array(nodes[::6]).T,
        ls="--",
        c=INK,
        lw=1.1,
        zorder=9.1,
        path_effects=[patheffects.withStroke(linewidth=1.7, foreground="white")],
    )
    for i, pos in enumerate(nodes):
        p.mark(pos, "o", INK, 3.55, "white", 0.55, 10)
    p.mark(nodes[4], "s", "none", 8, INK, 1.1, 11)
    p.mark(nodes[12], "o", "white", 6.2, INK, 1.2, 11)
    for i, label in [(0, "−10"), (2, "0"), (4, "+10")]:
        p.text(*(q(i, 0) + [0 if not i else -5, 9]), label, 8, "center")
        p.text(*(q(4, i) + [10, 7]), label, 8, "left")
    p.text(*(q(2, 0) + [-11, 27]), "S1 shift (%)", 8.6, "center", angle=-18.2)
    p.text(*(q(4, 2) + [43, 24]), "S2 shift (%)", 8.6, "center", angle=33.8)
    return {
        "nodes": len(z),
        "planar_triangles": len(TRIS),
        "floor_levels": levels,
        "projected_faces_consistently_oriented": True,
        "min_spacing_gt_pt": 12,
    }


def lookup(p, x, z, norm):
    """Signed node table. Individual labels carry the sign in monochrome."""
    w, h = 37.5, 15.5
    y = 519
    for j in range(5):
        for i in range(5):
            u, v = x + i * w, y + (4 - j) * h
            value = z[5 * j + i]
            colour = CM(norm(value))
            p.box(u, v, w, h, colour, "white", 0.72)
            lum = np.dot([0.2126, 0.7152, 0.0722], ((np.array(colour[:3]) + 0.055) / 1.055) ** 2.4)
            label = f"{value:+.3f}".replace("-", "−") if value else "0"
            p.text(u + w / 2, v + h / 2, label, 8, "center", "white" if lum < 0.19 else "#08141D")
            if (i, j) == (4, 0):
                p.box(u + 1.3, v + 1.3, w - 2.6, h - 2.6, "none", "white", 0.9, 5)
                p.box(u + 0.4, v + 0.4, w - 0.8, h - 0.8, "none", INK, 1, 5)
    for i, label in enumerate(("−10", "−5", "0", "+5", "+10")):
        p.text(x + (i + 0.5) * w, y + 5 * h + 8, label, 8, "center")
        p.text(x - 5, y + (4.5 - i) * h, label, 8, "right")
    p.text(x - 31, y + 2.5 * h, "S2 shift (%)", 8.6, "center", angle=90)
    p.text(x + 2.5 * w, y + 5 * h + 20, "S1 shift (%)", 8.6, "center")


def surface(p, d):
    p.title(7, 287, "d", "Independent shifts of the S1 and S2 prior centres")
    p.text(507, 287, "Δd from centre", 8.5, "right", SLATE)
    p.line((14, 303), (28, 303), INK, 0.9, "--")
    p.text(33, 303, "Equal shifts")
    p.mark((108, 303), "o", "white", 5.7, INK, 1)
    p.text(116, 303, "Centre")
    p.mark((174, 303), "s", "white", 7, INK, 1)
    p.text(182, 303, "Inward shifts (109 Ma gap)")
    p.line((315, 303), (330, 303), INK, 1.15)
    p.text(335, 303, "Δd = 0")
    p.mark((390, 303), "o", INK, 3.8)
    p.text(398, 303, "Tested setting")
    norm = mpl.colors.SymLogNorm(linthresh=0.002, vmin=-d.limit, vmax=d.limit, base=10)
    for off, (s, records) in zip([0, 257], d.response.items()):
        z = np.array([r["delta_d"] for r in records])
        p.text(off + 126, 319, s, 10, "center", bold=True)
        p.text(off + 126, 332, f"Inward Δd = {z[4]:+.4f}", 8.5, "center", SLATE)
        p.geometry[s] = oblique(p, off, z, norm)
        lookup(p, off + 49, z, norm)
    bar = p.fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=CM), cax=p.axes(102, 630, 340, 7), orientation="horizontal"
    )
    bar.set_ticks(
        [-0.2, -0.05, -0.01, -0.002, 0, 0.002, 0.01, 0.05, 0.2],
        labels=["−0.2", "−0.05", "−0.01", "−0.002", "0", "+0.002", "+0.01", "+0.05", "+0.2"],
    )
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.outline.set_linewidth(0.4)
    p.text(87, 634, "Δd", 9, "right", bold=True)
    p.text(
        258,
        665,
        "Linear height and symmetric logarithmic colour, linear within ±0.002",
        8.4,
        "center",
        SLATE,
    )


def figure3(d):
    p = Plate(678)
    decomposition(p, d)
    surface(p, d)
    return p
