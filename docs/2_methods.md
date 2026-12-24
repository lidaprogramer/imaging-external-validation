# Methods

| Measure | Question it answers | Ideal | How it can mislead |
|---|---|---|---|
| AUC | Are tumour patches ranked above normal ones? | 1 | Unchanged if every probability is far too high |
| Calibration intercept | Are the risks right on average? | 0 | Zero is possible while high and low risks are both wrong |
| O/E | Observed tumours / expected tumours | 1 | Same as above |
| Calibration slope | Are the risks too extreme (<1) or too cautious (>1)? | 1 | Slope 1 with a wrong intercept is still wrong |
| ICI | Mean distance between the smoothed curve and the prediction | 0 | Depends on the smoother and on who is in the sample |
| ECE | Binned version of the same idea | 0 | Changes with the number of bins; reported for comparison only |
| Brier | Mean squared error of the probability | 0 | Depends on prevalence |
| Net benefit | Is acting on the model better than flagging all or none? | Higher | Only meaningful at sensible thresholds and prevalence |

**Discrimination and calibration are separate properties.** A model can rank perfectly and still
report 90% where 40% is true. A hospital that sets a threshold on the probability is relying on
calibration.

## Why resample patients

Thousands of patches can come from a handful of patients. Treating patches as independent makes
intervals look far more precise than the evidence allows. The bootstrap here redraws whole
patients. With about ten or fewer patients per hospital, even these intervals tend to be too
narrow, so read them as a lower bound on the uncertainty.

Intervals are left empty if more than 20% of the bootstrap samples could not be computed.

## Smoothed calibration curve

Logistic regression of the outcome on a restricted cubic spline of the logit (four knots). If the
spline cannot be fitted, a straight line is used. If the classes are perfectly separated, the code
returns "not estimable" instead of a very large number.

## Sample size

`samplesize.py` follows Riley et al. (2024) for O/E, AUC and slope. These formulas assume
independent observations, so the report adds a design effect, `1 + (m - 1) x ICC`, where `m` is
the number of patches per patient and the ICC is that of the prediction errors. This is an
approximation added here. It is not part of the published method.

## Local updating

| Method | Changes | Needs |
|---|---|---|
| Intercept | Average level | Least data |
| Logistic | Level and spread | More data |
| Isotonic | Any increasing shape | Most data; overfits small samples |

For each size, patients are drawn at random to fit the update, and all other patients test it.
Failed fits are counted and shown.

## Prevalence

The benchmark contains about 50% tumour patches by design. The scenario reweights the external
data to a lower prevalence and applies Bayes' rule to the predictions. It assumes that tumour and
normal patches look the same at the new prevalence. That assumption cannot be tested here.

## References

- Riley RD et al. Evaluation of clinical prediction models (part 3): calculating the sample size
  required for an external validation study. *BMJ* 2024;384:e074821.
- Riley RD et al. Evaluation of clinical prediction models (part 2): how to undertake an external
  validation study. *BMJ* 2024;384:e074820.
- Collins GS et al. TRIPOD+AI statement. *BMJ* 2024;385:e078378.
- Bandi P et al. From detection of individual metastases to classification of lymph node status at
  the patient level: the CAMELYON17 challenge. *IEEE Trans Med Imaging* 2018;38(2):550-560.
- Koh PW et al. WILDS: a benchmark of in-the-wild distribution shifts. arXiv:2012.07421.
