# Changelog

## v1.2 (submission)

- `experiments/exp_p_ml.py`: new `exact_rule` (exact finite-change labels by the rank-one update, no training) and an
  optional relative tolerance `tol` for `analytic_rule` (default 0 keeps the original sign-only rule).
- `experiments/exp_v_rules.py` (Experiment V, `python run.py --rules`): exact rule, sign-only and tolerance
  first-order rules, tolerance sweep and repeated timing on the 2,700 Experiment P networks.
- `tests/test_rules.py`: exact rule equals refactorization labels; Sherman-Morrison update uses R_ij - R_ii;
  tolerance rule defaults and monotonicity.
- `run.py`: `--audit` and `--rules` documented; superseded manuscript drafts removed from `manuscript_build/`.

## v1.1 (revision)

### EIX audit (envirokinetish/eix.py) — defects found and fixed
1. **Silent clipping of infeasible weakenings.** A change `k_ij + delta < 0` was clipped to zero while the
   attribution used the unclipped `delta`, so attribution completeness failed. Now rejected with `ValueError`.
2. **Repeated changes to one transfer.** Two entries for the same (i, j) produced one attribution key that
   overwrote the other. Changes (and removals) are now merged before evaluation.
3. **Intervention that destroys stability.** A deletion closing a trap produced a singular resolvent
   (numpy error or meaningless numbers). Now detected (spectral abscissa) and reported explicitly.
4. **Shapley baseline ignored removals.** `shapley_exact` now accepts removals as players; efficiency is tested.
5. **Negative inputs.** Negative initial masses or weights (outside the theory) are rejected.
6. **Zero baseline risk.** Rendering divided by J = 0; relative changes are now omitted when J = 0.
7. **Purification flag tolerance.** The flag used a relative tolerance only; an absolute tolerance relative to
   total persistence avoids spurious flags from round-off in compartments with ~0 burden.
8. **New options.** `motifs=False` (skip the decompositions for speed), `t_peak` (P4 flag), post-intervention
   potentials `Pp` in the report.
Regression tests: tests/test_v11.py (`test_eix_*`, `test_shapley_with_removal_efficiency`, `test_peak_flag_option`).

### New modules
- `rpkd.py` — exact Risk-Preserving Kinetic Distillation (Schur complement, dense or sparse), RPKD-L certified
  truncated regular splitting, a posteriori two-sided certificates (verified positive direction), naive lumping
  baseline.
- `hypermotif.py` — KinetiMotif-119 (all 119 walk-realizable classes on 2-4 compartments), HyperMotif
  SCC-chain split of long walks, adaptive dictionary.
- `nonlinear.py` — cooperative nonlinear models (Langmuir sorption, Michaelis-Menten removal), adjoint
  (time-varying risk potential) gradients, Kamke comparison tests.
- `largegraph.py` — sparse LU workflows for 10^3-10^4 compartments, all-edge gradients, Sherman-Morrison,
  sparse KinetiMotif-119 and HyperMotif, watershed and random-geometric generators.
- `inca.py` — NCA feature weights (Yang et al. 2012), INCA and CWINCA (clearly labelled re-implementations).
- `fuzzy.py` — exact componentwise robust potential ranges (robust policy iteration) and sign certification
  with bisection; the v1.0 M-matrix enclosure is kept for comparison.

### MATLAB / Octave
- New: `ek_rpkd_schur.m`, `ek_robust_potential.m`, `ek_crosscheck.m`.
- All MATLAB functions were executed under GNU Octave 8.4.0 and cross-checked against Python on 50 random
  cases (experiments/exp_s_crosscheck.py; max relative difference 1.9e-11).

### Experiments added
K (RPKD), L (KinetiMotif-119 / HyperMotif), M (nonlinear safety), N (tightened fuzzy certificates),
O (1,000-10,000 compartments), P (external ML validation, INCA/CWINCA), Q (tracer prediction intervals),
R (published SVE operate/rebound cycles), S (Octave cross-check).

## Final revision
- `rpkd.dynamic_distill` (RPKD-M): memory-preserving distillation by D-orthogonal block-Krylov moment matching;
  stable by construction, integrated risks exact (SI S30).
- `rpkd.targeted_bounds`, `rpkd.rpkd_L_certificate_tight`: tighter certified RPKD-L upper bounds.
- `eix.answers`: the seven EIX questions (how much, why, media, pathways, removed or moved, class, verification);
  EIX motif attribution now uses KinetiMotif-119 and HyperMotif labels; fate of removed mass and verdict added.
- `rpkd.schur_distill` rejects non-Hurwitz operators (closed reservoirs) explicitly.
- Unified Nature-style palette (`style.py`) for all figures; new square architecture figure (`make_figure1.py`).
- Removed unused code: `memory.reduced_residual`, `kinetics.second_order_sensitivity`, `rpkd.potential_groups`,
  `rpkd.rpkd_report`.
- Single entry point `run.py`; quick mode writes to separate folders.
- Experiments: K4 (RPKD-M), K3b (tight RPKD-L), T1-T4 (EIX answers, attribution consistency, adaptive-dictionary
  stability, certificate ablation), Q temporal intervals, M4b targeted interaction search.

## Revised package

Disjoint day-100/day-110 calibration audit; fixed common-scale residual score and temporal-block RMSE, portable NPZ cache; integrated EIX; direction-sensitive text; zero-change motif coverage; nonconvergence rejection; deterministic feasible deletion regression. The original Q results are exploratory, and SVE trends do not establish a storage mechanism. No new independent site was analyzed.
