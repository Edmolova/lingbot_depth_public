# lingbot_depth_public

Public code and result artifacts for **crack depth and physical-volume recovery** with a
single multi-modal model (MDMModel), covering sub-millimetre *fine* cracks and centimetre *wide*
grooves with **no ground-truth scale and no scale head** at inference.

> **Dependencies are provided separately.** This repository contains only the
> crack-depth pipeline scripts, their configuration, and the reported results. The
> `lingbot_depth` Python package and the `akai_lingbot_depth` model definition (MDMModel) are
> **not** included here; obtain them from the authors / the shared archive below. The scripts
> below will not run without them.

## Trained model weights

The trained model weights (`best_model.pt`), shared via Baidu Netdisk:

- Link: <https://pan.baidu.com/s/1S7TSrhdgGs7B4EabHP2qpA?pwd=iv53>
- Extraction code: `iv53`

## Method (one paragraph)

The observed depth is decomposed into a healthy surface and a non-negative residual,
`Z_obs = Z_s + R`, predicted by a two-channel `depth_head`. The residual is regressed as a dimensionless profile `r` with `R = s·r`; the per-sample scale
`s` is recovered at inference by a deterministic geometric estimator (quadratic fit to the
healthy depth, 95th percentile of the depth rise over the residual support). The physical volume
follows as
`V = ∫ R (z/fx)(z/fy) du dv`. Inside the crack the surface is regularised with a TV penalty and
the decomposition consistency `Z_s + R ≈ Z_obs`, so the surface acts as a smooth "lid". Fine
cracks additionally use a metric depth reconstructed from registered 3D scans so the groove is
observable for both regimes.

## Repository layout

```
scripts/   crack-depth dataset construction, training, evaluation, visualization
config/    configuration for the unified dataset, metric-depth dataset, and the main model
results/   reported metrics (summary.json, per_sample.csv) and the training curve
figures/   qualitative result figures (2D gallery, calibration scatter, 3D profiles)
docs/      real-robot gluing pipeline and safety-execution notes (Chinese)
```

## Reported results (test split)

Evaluated without ground-truth scale and without a scale head; scale `s` from the geometric
estimator only, volume integrated as physical mm³.

| Regime | n | R-MAE (mm) | Vol. error | Vol. corr | Vol. slope | Support IoU |
|---|---|---|---|---|---|---|
| Fine crack  | 32 | 0.043 | 0.110 | 0.984 | 0.987 | 0.42 |
| Wide groove | 8  | 1.58  | 0.090 | 0.974 | 1.079 | 0.71 |

## Pipeline (reference)

```bash
# 1) build the unified depth dataset and the metric-depth variant
python scripts/build_unified_crack_depth_dataset.py --config config/crack_depth_unified_dataset.yaml
python scripts/construct_metric_depth_dataset.py   --config config/crack_depth_metric_dataset.yaml

# 2) train the main model (surface + residual, geometric scale, seam constraint)
python scripts/train_crack_depth_scaled.py --config config/crack_depth_scaled_main.yaml

# 3) evaluate (GT-free geometric scale, physical mm^3) and visualize
python scripts/evaluate_crack_depth_scaled.py  --config config/crack_depth_scaled_main.yaml --split test
python scripts/visualize_crack_depth_scaled.py --config config/crack_depth_scaled_main.yaml --scale-source geom
```

Note: the config files use a `./data_root` placeholder for the authors' data/checkpoint root
(datasets, pretrained weights, output directory). Adjust `./data_root` and the paths to your
setup.

## Figures

- `figures/samples_grid.png` — qualitative surface–residual decomposition (fine + wide).
- `figures/scatter_gt_vs_pred.png` — pixel-level measured-vs-predicted calibration.
- `figures/surface3d_fine.png`, `figures/surface3d_coarse.png` — 3D residual profiles.

## License

Released for research use. See `LICENSE`.
