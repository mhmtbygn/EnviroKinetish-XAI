# Data acquisition

## 1. EPA tracer breakthrough curve (real field observations)

* Dataset: *On Tracer Breakthrough Curve Dataset Size, Shape, and Statistical Distribution*,
  U.S. EPA Office of Research and Development. DOI: https://doi.org/10.23719/1518497
  (catalog page: catalog.data.gov, dataset "on-tracer-breakthrough-curve-dataset-size-shape-and-statistical-distribution").
* Licence: EPA ScienceHub licence.
* Related article: Field, M.S. (2020) Advances in Water Resources 141, 103596.
* Download `Tracer_Conversion.zip` and extract `DATA.DAT` and `Back.dat` into `data/epa_tracer/`.
* Format: line 2 = Unix time of injection; subsequent rows `unix_time value flag`; `*` marks
  fluorometer download times (removed by the loader). Units of the value are not stated in the files.

## 2. DaRUS-3249 diffusion-sorption simulations (numerical, not experimental)

* Dataset: *Replication Data for: Learning Groundwater Contaminant Diffusion-Sorption Processes with
  a Finite Volume Neural Network*, DOI: https://doi.org/10.18419/darus-3249 (Praditia et al.).
* Download `linear.rar`, `freundlich.rar`, `langmuir.rar` and extract so that
  `data/darus/<isotherm>/<isotherm>_<split>/sample_c.npy` exists (splits: train, test, ext).
  Only `sample_c.npy`, `sample_ct.npy`, `t_series.npy` and `x_series.npy` are used; the
  point-sample folders `train/` and `val/` are not needed.

## 3. PANGAEA column experiment (not used)

* DOI https://doi.org/10.1594/PANGAEA.982647 (CC BY 4.0) was verified to exist but could not be
  downloaded from the computing environment used for this study.

## 4. Candidate independent field dataset (not analyzed)

EPA Water Quality Data CP, DOI https://doi.org/10.23719/1531692, field-scale permeable reactive barrier, groundwater monitoring wells and surface water. Catalog: https://catalog.data.gov/dataset/water-quality-data-cp . Workbook: https://pasteur.epa.gov/uploads/10.23719/1531692/Water%20Quality%20Data%20CP.xlsx . Download failed in this environment; verify dates, intervention records, matched controls, units and repeated measurements before treating the dataset as external causal validation.
