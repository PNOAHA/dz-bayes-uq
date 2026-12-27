"""Fixed double-column canvas, paired panels and orthographic vector projection.

All screen positions are in points from the upper left. Depth is never used
to rescale symbols, labels or distances.
"""

from frozen import digest

from itertools import combinations
from unittest.mock import patch

from fontTools import subset

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.text import Text
from PIL import Image

INK, SLATE = "#162E40", "#445F71"
BLUE, ORANGE, GREEN = "#006DA9", "#BD4909", "#007960"
LIGHT, GRID, WARM = "#F1F5F7", "#CAD7DE", "#FAEBD7"
COLORS = [BLUE, ORANGE, GREEN]
MARKS = ["o", "s", "^"]
GRADE = {"hard": (BLUE, "o"), "soft": (ORANGE, "s"), "very soft": (GREEN, "^")}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": SLATE,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "lines.linewidth": 1,
        "path.simplify": False,
        "figure.dpi": 144,
        "savefig.facecolor": "white",
    }
)


def projector(origin, turn, elevation, scales):
    """Rotate a right-handed frame and drop the line-of-sight coordinate."""
    t, b = np.radians([turn, elevation])
    matrix = np.array(
        [[np.cos(t), np.sin(t), 0], [np.sin(t) * np.sin(b), -np.cos(t) * np.sin(b), -np.cos(b)]]
    )
    assert np.allclose(matrix @ matrix.T, np.eye(2))

    def project(x, y, z=0):
        return np.asarray(origin) + matrix @ (np.array([x, y, z]) * scales)

    return project


class PDFOptions(subset.Options):
    """Keep the DejaVu font license and attribution records in embedded subsets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name_IDs = ["*"]


class Plate:
    def __init__(self, height, width=516):
        self.w, self.h = width, height
        self.geometry = {}
        self.fig = plt.figure(figsize=(width / 72, height / 72))
        self.paper = self.axes(0, 0, width, height)
        self.paper.set(xlim=(0, width), ylim=(height, 0))
        self.paper.set_axis_off()

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])

    def text(self, x, y, label, size=8, align="left", color=INK, bold=False, angle=0, **kw):
        return self.paper.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            fontsize=size,
            fontweight="bold" if bold else "normal",
            color=color,
            rotation=angle,
            zorder=20,
            **kw,
        )

    def title(self, x, y, letter, title):
        self.text(x, y, "(" + letter + ")", 10.5, bold=True)
        self.text(x + 22, y, title, 10.5, bold=True)

    def line(self, a, b, c=GRID, lw=0.65, ls="-", z=2):
        self.paper.add_line(Line2D(*zip(a, b), color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z))

    def poly(self, points, fc, ec="none", lw=0.5, z=1):
        self.paper.add_patch(
            Polygon(points, facecolor=fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=z)
        )

    def box(self, x, y, w, h, fc, ec="none", lw=0.55, z=0):
        self.paper.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))

    def mark(self, p, m, c, size=5, ec="white", ew=0.55, z=8):
        self.paper.plot(*p, ls="", marker=m, ms=size, mfc=c, mec=ec, mew=ew, zorder=z)

    def key(self, x, y, label, c, m, fill=True):
        self.mark((x, y), m, c if fill else "white", 5, c, 0.9)
        self.text(x + 7, y, label)

    def audit(self):
        """Test visible label boxes and print sizes at output resolution."""
        self.fig.set_dpi(300)
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        items = []
        for t in self.fig.findobj(Text):
            if not t.get_visible() or not t.get_text().strip():
                continue
            b = t.get_window_extent(renderer)
            if b.width and b.height:
                items.append((t, b))
        pairs = []
        for (u, b), (v, c) in combinations(items, 2):
            if b.overlaps(c):
                pairs.append([u.get_text(), v.get_text()])
        page = self.fig.bbox
        outside = [
            t.get_text()
            for t, b in items
            if not (page.contains(b.x0, b.y0) and page.contains(b.x1, b.y1))
        ]
        return {
            "text_count": len(items),
            "min_pt": min(t.get_fontsize() for t, b in items),
            "text_intersections": pairs,
            "off_page": outside,
        }

    def export(self, name, out):
        if name.startswith(("Fig3", "Fig6")):
            self.fig.canvas.draw()
            for axis in self.fig.axes:
                axis.tick_params(axis="both", which="major", labelsize=8.8)
            for label in self.fig.findobj(Text):
                if label.get_fontsize() < 8.8:
                    label.set_fontsize(8.8)
        info = self.audit()
        info.update(canvas_points=[self.w, self.h], geometry=self.geometry)
        print(name, info)
        assert not info["text_intersections"] and not info["off_page"] and info["min_pt"] >= 8
        for ext in ("png", "pdf"):
            path = out / (name + "." + ext)
            meta = {"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"} if ext == "pdf" else {}
            if ext == "pdf":
                # Matplotlib creates subset.Options internally during PDF export.
                with patch.object(subset, "Options", PDFOptions):
                    self.fig.savefig(path, dpi=300, metadata=meta)
            else:
                self.fig.savefig(path, dpi=300, metadata=meta)
            info[ext + "_sha256"] = digest(path)
        with Image.open(out / (name + ".png")) as im:
            ink = np.any(np.asarray(im)[:, :, :3] < 245, axis=2)
            y, x = np.where(ink)
            margin = [
                int(x.min()),
                int(y.min()),
                int(im.width - 1 - x.max()),
                int(im.height - 1 - y.max()),
            ]
            info["white_margins_px_left_top_right_bottom"] = margin
            assert min(margin) > 5, margin
            info["pixels"] = im.size
            info["dpi"] = im.info["dpi"]
            assert max(abs(v - 300) for v in info["dpi"]) < 0.01
        plt.close(self.fig)
        return info
