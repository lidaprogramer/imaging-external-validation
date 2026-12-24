# External validation and calibration of an imaging classifier

**Question:** a tumour classifier is developed in three Dutch hospitals. Can its probabilities be
trusted in two hospitals it has never seen? If not, how many local patients does it take to repair
them?

This repository answers that with public histopathology images (CAMELYON17-WILDS), as a
pre-specified validation study rather than a leaderboard entry. The focus is on what happens
*after* a model has been trained.

> **Status:** the pipeline is tested. Results on the real images are produced by the Colab notebook
> and are not in the repository yet.

## What it does

| Step | How |
|---|---|
| Separate hospitals | Development: 0, 3, 4. External: 1, 2. No patient on both sides, enforced in code |
| Two models | Simple colour and texture features first, then frozen ResNet-50 features. Both use penalised logistic regression |
| Internal validation | Nested cross-validation, grouped by patient |
| External validation | One frozen model, reported per hospital |
| Calibration | Intercept, slope, O/E, smoothed curve, ICI |
| Uncertainty | Bootstrap of whole patients, not patches |
| Decision | Pre-specified acceptance ranges: *met*, *not met* or *inconclusive* |
| Study size | Riley et al. criteria, with a correction for correlated patches |
| Local updating | Intercept, logistic and isotonic updates with 1 to 5 local patients |
| Prevalence | What happens when tumour is rarer than in the 50/50 benchmark |
| Failure analysis | Worst slides, most confident errors, measured image shift |

## Run it

**Software check** (about a minute, no download, generated cartoon images):

```bash
pip install -e ".[dev]"
pytest
extval run configs/demo.yaml      # writes results/demo/RESULTS.md
```

**Real study** (10.7 GB download, GPU recommended): open
[`notebooks/camelyon17_colab.ipynb`](notebooks/camelyon17_colab.ipynb) in Google Colab, or:

```bash
pip install -e ".[deep]"
extval download --data-dir data/camelyon17
extval run configs/camelyon17.yaml
```

**Your own model, any modality:** save a CSV with columns `patient, center, y, p`, then:

```bash
extval check predictions.csv
```

## Layout

```
configs/      study settings, fixed before the external hospitals are examined
src/extval/   metrics, bootstrap, recalibration, sample size, failure analysis, pipeline
tests/        checks against scikit-learn, statsmodels and pmvalsampsize
notebooks/    Colab notebook for the real run
docs/         protocol, methods, data, reporting checklist
results/      generated reports
```

## Read next

1. [Protocol](docs/1_protocol.md): what was decided in advance, and why
2. [Methods](docs/2_methods.md): each metric, what it means and how it can mislead
3. [Data and limitations](docs/3_data_and_limitations.md)
4. [Reporting checklist](docs/4_reporting_checklist.md)
5. [Interpretation guide](docs/5_interpretation_guide.md)

## Limits in one paragraph

This is a methods demonstration, not a clinical validation. The unit is a small image patch, the
class balance is artificial, and each hospital contributes only 10 slides. Intervals from so few
patients are themselves uncertain. The model must not be used for diagnosis.

## Licence

Code: MIT. Images: CC0, from [CAMELYON17](https://camelyon17.grand-challenge.org/) through
[WILDS](https://wilds.stanford.edu/). They are not redistributed here.
