"""Paths for the offline Figure 1 workflow."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def default_cache():
    """Read the external map layers from a user-selected directory."""
    return Path(os.getenv("FIG1_CACHE") or ROOT.parents[2] / "fig1-cache").expanduser()


def cache_argument(parser):
    parser.add_argument(
        "--cache-dir", type=Path, default=default_cache(),
        help="Directory holding the four GeoTIFFs and two ZIPs (default FIG1_CACHE or fig1-cache beside this release)",
    )
