# Supplemental Material

This directory hosts additional results that did not fit within the page limit
of the main IEEE RA-L paper. The canonical artifact is
[`supplemental.pdf`](supplemental.pdf), compiled from
[`supplemental.tex`](supplemental.tex).

## Contents

| Section | Topic |
|---|---|
| 1 | Additional ablation row: Triplet Loss + No Encoder MLP |
| 2 | Full YOLOv11-detection results on the sequence-based CODa Re-ID split |
| 3 | Qualitative comparison of CODa Re-ID and ScanNet observation diversity |
| 4 | Occlusion robustness curves (mAP, top-1, top-5 vs. % occluded area) and naturally-occluded examples in the dataset |
| 5 | Margin-sensitivity ablations on the region-based CODa Re-ID split and on ScanNet |

## Compiling

```bash
cd docs
pdflatex supplemental.tex
pdflatex supplemental.tex     # second pass to resolve \tableofcontents references
```

## Figure assets

`supplemental.tex` expects PNG/PDF figure assets under
`docs/figures/supplemental/`:

- `coda_reid_examples.png` — multi-row grid of CODa Re-ID instances under
  varied weather/lighting/viewpoint
- `scannet_example.png` — single-row ScanNet example
- `occlusion_chart_mAP.pdf`, `occlusion_chart_top-1.pdf`,
  `occlusion_chart_top-5.pdf` — occlusion robustness curves
- `occlusion_dataset_examples.png` — naturally occluded CODa Re-ID examples
- `margin_region.pdf`, `margin_scannet.pdf` — margin sensitivity plots

All figures are committed under `docs/figures/supplemental/`; the source
LaTeX in `docs/supplemental.tex` references them directly. To regenerate
plots from the underlying experiment data, see the corresponding experiment
configs under [configs/experiment/](../configs/experiment/).
