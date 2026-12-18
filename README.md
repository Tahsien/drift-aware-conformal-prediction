# Drift-Aware Conformal Prediction: Experiment Code

Code for the paper **"Drift-Aware Conformal Prediction for Reliable Data Analytics: A Mathematical and Empirical Evaluation"** by Zenab Alrikaby, Lamyaa Al-Omairi and Naseer Ali Hussien.

A single script, `experiment.py`, produces every number, table and figure in the paper:

- a synthetic prequential benchmark with 5 regimes (stationary, abrupt variance, gradual variance, mean shift and variance decrease), 30 seeds and 7 calibration rules (Fixed, Rolling-60, Rolling-240, ACI, quantile tracking, one-sided dual-window gate and two-sided dual-window gate)
- coverage, worst-block coverage, width and interval (Winkler) score, reported as mean, SD and 95% CI across seeds
- paired Wilcoxon signed-rank tests with Holm correction
- a one-at-a-time sensitivity analysis of the hand-set parameters
- a real stream: half-hourly electricity demand for England and Wales (Taylor, 2003), which ships with the `pmdarima` package, so nothing needs to be downloaded

## Requirements

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Run

```bash
python experiment.py
```

The run takes about 30 seconds on a laptop CPU. Results are written to `./results/`:

| File | Contents |
|---|---|
| `per_seed.csv` | every metric for every regime, seed and method |
| `summary.csv` | mean, SD and 95% CI half-width (Table I) |
| `paired_tests.csv` | paired differences, Wilcoxon p-values and Holm-adjusted p-values (Table II) |
| `sensitivity.csv` | one-at-a-time sensitivity analysis (Table III) |
| `real_stream.csv` | electricity-demand results with block-bootstrap CIs (Table IV) |
| `fig1.png`, `fig2.png`, `fig3.png` | figures 1 to 3 |

All randomness is seeded, so repeated runs give identical results.

## Citation

If you use this code, please cite the paper and this software archive. Citation metadata is in `CITATION.cff`.

## Licence

MIT. See `LICENSE`.
