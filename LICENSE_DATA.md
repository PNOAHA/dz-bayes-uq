# Data licence — CC-BY-4.0

The data files in this repository — `data/grains_bayes_gpu.parquet`, the
derived result tables under `data/results/`, the input sample compilations
under `data/realdata_k1_samples/`, and the rendered figures under
`figures_rendered/` — are released under the Creative Commons Attribution 4.0
International licence (CC-BY-4.0): https://creativecommons.org/licenses/by/4.0/

Attribution: Pan, Lujia (2026), dz-bayes-uq — GPU-accelerated Bayesian
uncertainty quantification for detrital-zircon provenance unmixing (code and
data), Zenodo. See CITATION.cff for the preferred citation.

The input grain-age samples are compiled from two openly licensed (CC-BY)
per-grain detrital-zircon databases (the OneDZ compilation and the Puetz
database); each sample CSV carries its original `source_doi` in the `#` header.
Retain these headers and cite the original sources on reuse.

The code (code/, analysis/, figures/) is licensed separately under MIT — see
LICENSE.

## Version 2.0.0

The preceding terms and attribution remain in force for the original release.
The MIT licence in the accompanying LICENSE also covers the author's Python
and shell code in `v2.0.0/`. The author's data, derived tables, numerical
ledger, simulation summaries, figure inputs and rendered figures in that
directory are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the author, link the licence and identify any changes.

Please cite Pan, Lujia (2026). *Grading the stability of detrital-zircon mixing weights in Bayesian provenance analysis: Jurassic–Cretaceous samples from Northeast Asia*. Version 2.0.0, code and data.
[Zenodo concept DOI](https://doi.org/10.5281/zenodo.21242245).

The 15 input CSVs retain the OneDZ or Puetz compilation identifier and the
original study DOI in each header. Cite the compilation and original studies
and preserve the headers. The data licence does not change third-party terms.

### Map sources

- NOAA National Centers for Environmental Information (2022), [ETOPO 2022
  15 Arc-Second Global Relief Model](https://doi.org/10.25921/fd45-gt74).
  The four surface-elevation tiles used for shaded relief are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Made with [Natural Earth](https://www.naturalearthdata.com/). The 1:10 million
  lakes and coastline layers are [public domain](https://www.naturalearthdata.com/about/terms-of-use/).
- These external layers retain their original terms. The [map instructions](v2.0.0/fig1/README.md)
  identify the exact inputs for regeneration. The raw layers are distributed
  by the providers.
