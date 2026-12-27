# Figure 1 · Tectonic setting and sample locations

The offline renderer combines the supplied sample table and tectonic geometry with six external map files. To view the archived map, use the supplied PDF or PNG. Only regeneration requires the map downloads.

## Map data

- NOAA National Centers for Environmental Information (2022). [ETOPO 2022 15 Arc-Second Global Relief Model](https://doi.org/10.25921/fd45-gt74), version 1, [CC0 1.0](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem%3Aetopo_2022). Use the [surface elevation GeoTIFFs](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/) for N45E105, N45E120, N60E105 and N60E120. The four tiles total 127,231,912 bytes. Surface elevations and seabed depths are in metres relative to EGM2008.
- Natural Earth [1:10 million lakes](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-lakes/) (5.0.0) and [coastline](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-coastline/) (5.0.0-pre9), [public domain](https://www.naturalearthdata.com/about/terms-of-use/). The map draws the lake polygons and uses coastline vertices to check registration against the zero contour of the relief grid.

The [input inventory](data/sources.json) gives the six direct URLs, original sizes and SHA-256 digests for the files retrieved on 26 December 2026. Run the commands below from `v2.0.0/`. The first command prints those URLs without connecting to the internet.

```sh
python -B fig1/describe_inputs.py
```

Save those six files under their original names in one directory, for example `../../fig1-cache/`. Keep both ZIP files intact. The six files total 132,651,048 bytes. If a provider has replaced a download, use a copy that matches the recorded digest. The verification step rejects changed files.

## Reproduction

The tested environment uses Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0, contourpy 1.4.0 and Poppler 26.12.0 with `pdftoppm` on PATH. Keep Python assertions enabled. Font rendering and PDF compression can vary across installations.

```sh
python -B fig1/prepare.py
python -B fig1/describe_inputs.py --cache-dir ../../fig1-cache --check
python -B fig1/render_fig1.py --cache-dir ../../fig1-cache --output-dir ../../fig1-render
```

The optional first command regenerates 15 sample rows at 11 coordinate pairs from the numerical ledger. It also reconstructs six smoothed traces from the control points in [frozen_geometry.json](data/frozen_geometry.json) using four Chaikin passes and compares both results with the supplied files. The control points, thrust symbols and arrow anchors derive from the original regional map. For a separate geometry comparison, `--original-pdf` accepts the original map with the exact SHA-256 specified in `prepare.py`. This earlier PDF is optional and is excluded from this release.

The last command checks every input before plotting. Set `FIG1_CACHE` to specify the cache location when omitting `--cache-dir`. Choose a new output directory for each run. It receives `Fig1_study_area_samples.pdf`, a 300 dpi PNG with the same stem and `data_fidelity_fig1.json` with registration, marker, layout and provenance checks.

The map uses a WGS 84 Lambert conformal conic projection centred on 120°E, 46.5°N with standard parallels at 40°N and 52°N. Relief spans 105–135°E and 38–55°N. At regional scale some nearby markers overlap. Panels b and c show the underlying coordinates at larger scales. The revised Tanlu arrows show sinistral motion, with the northwestern side moving southwest and the southeastern side moving northeast.
