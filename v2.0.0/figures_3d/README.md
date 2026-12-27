# Figures 2, 3 and 6 and the graphical abstract

Run from the repository root with Python assertions enabled. The renderer reads the released ledger and tables, then checks all eleven CSV exports in `inputs/`. No fitting or sampling is needed.

```sh
python -B v2.0.0/figures_3d/render.py --output ../plates-3d
```

Each figure is saved as a 300 dpi PNG and a vector PDF. The same directory receives `data_fidelity.json` with input and output hashes, plotting coordinates, checks against 13,394 distinct ledger fields, software versions and label bounds. Use a separate output directory for each run.

To test newly generated exports, point `--plot-data` at the directory created by the figure workflow in the [repository README](../../README.md). For a rebuild under `../rebuilt`, run

```sh
python -B v2.0.0/figures_3d/render.py --output ../plates-3d-rebuilt \
  --plot-data ../rebuilt/stage2_figures_tables_20261226/work/figure_data
```

The renderer checks each CSV against its expected SHA-256 before parsing it. Changes in CSV formatting, including line endings and floating-point precision, can cause this check to fail. The standalone renderer was tested with Python 3.12.16, NumPy 2.5.5, Matplotlib 3.11.2, Pillow 13.0.0 and fontTools 4.68.0. The integrated rebuild also matched with fontTools 4.69.1. The PDF exporter retains the DejaVu font license records. Other library versions can change font embedding or rasterization.

| Module | What the display encodes |
| --- | --- |
| `weights.py` | Mean weights determine position in the ternary plane. The stem height is the S3 scan SD. The graphical abstract uses Table 1 sample order. |
| `variance.py` | The variance decomposition and two prior-centre response surfaces use the same measured values as the tables and Fig. S3. Each surface joins 25 nodes with 32 planar triangles for display. |
| `coverage_plot.py` | Each stem marks a tested combination of generator, sample size and true S3 weight. The lower panels show 2,400 individual S3 fits. |
| `plate.py` | Orthographic projection, layout, text bounds and export. |
| `frozen.py` | Data integrity checks, numerical comparisons and derived quantities. |
