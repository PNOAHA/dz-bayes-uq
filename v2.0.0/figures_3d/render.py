"""Render Figures 2, 3 and 6 and the graphical abstract from the released analysis."""

import argparse
import json
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from frozen import ROOT, Freeze, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="directory for the four PNG/PDF pairs and the data checks")
    parser.add_argument("--plot-data", type=Path, default=ROOT / "inputs",
                        help="directory containing the eleven CSV exports (default: bundled copies)")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT.parent):
        parser.error("choose an output directory outside the versioned bundle")
    data = Freeze(args.plot_data)
    audit = data.evidence()

    import coverage_plot
    import fontTools
    import matplotlib as mpl
    import numpy as np
    import variance
    import weights
    from PIL import Image

    figures = {
        "Fig2_weights_uncertainty_3d": weights.figure2,
        "Fig3_variance_sensitivity_3d": variance.figure3,
        "Fig6_coverage_false_hard_3d": coverage_plot.figure6,
        "Graphical_Abstract_3d": weights.graphical,
    }
    out.mkdir(exist_ok=True, parents=True)
    audit["software"] = {
        "python": platform.python_version(),
        "matplotlib": mpl.__version__,
        "numpy": np.__version__,
        "fonttools": fontTools.__version__,
        "pillow": Image.__version__,
    }
    audit["code_sha256"] = {f.name: digest(f) for f in sorted(ROOT.glob("*.py"))}
    audit["projection"] = {
        "formula": "X = x cos(t) + y sin(t), Y down = (x sin(t) - y cos(t)) sin(b) - z cos(b). Scales in code apply before rotation.",
        "cameras": {
            name: {"turn": mod.TURN, "elevation": mod.ELEVATION, "azimuth": mod.TURN - 90}
            for name, mod in [("Fig2a_and_GA", weights), ("Fig3d", variance), ("Fig6a", coverage_plot)]
        },
        "Fig3d": {
            "floor": variance.FLOOR,
            "top": variance.TOP,
            "box_aspect": [1, 1, 0.75],
            "triangles_zero_based": variance.TRIS.tolist(),
            "node_order": "S1 varies fastest, then S2",
            "interpolation": "Piecewise planar. Same triangles for height and floor contours. 64 colour bands on faces, signed values in separate grids.",
        },
        "notes": "Orthographic, no coordinate jitter. Fig6 separates G0 and G1 with six categorical slots per panel. No surface between simulations. GA columns follow Table 1.",
    }

    audit["rendered"] = {name: draw(data).export(name, out) for name, draw in figures.items()}
    (out / "data_fidelity.json").write_text(
        json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
