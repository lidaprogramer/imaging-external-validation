# Protocol

The settings live in [`configs/camelyon17.yaml`](../configs/camelyon17.yaml). Commit that file
**before** running the study, so the Git history shows that the decisions came first. If something
has to change afterwards, record it under *Deviations* with the reason.

| Decision | Choice | Reason |
|---|---|---|
| Target | Tumour in the central 32 x 32 pixels of a patch | Definition used by the dataset |
| Development hospitals | 0, 3, 4 | The training hospitals of the WILDS benchmark |
| External hospitals | 1, 2, reported separately | Pooling can hide one failing hospital |
| Sampling | 8,000 random patches per hospital | Equal contribution and a manageable run time |
| Primary model | Frozen ResNet-50 features, logistic regression | Reproducible, with few choices to overfit |
| Comparator | 23 colour and texture features | Shows whether the deep features earn their place |
| Tuning | Penalty only, by log loss, grouped by patient | Log loss rewards honest probabilities |
| Primary measures | AUC, calibration slope, O/E | Ranking, spread and average level of the risks |
| Uncertainty | 1,000 bootstrap samples of patients | Patches from one patient are not independent |
| Acceptance | AUC 0.85 or more; slope and O/E 0.80 to 1.25 | **Illustrative.** Real limits follow from intended use |

## Decision rule

- **Met:** the whole 95% interval is inside the range.
- **Not met:** the whole interval is outside the range.
- **Inconclusive:** anything else. This is a statement about the study, not the model.

## Rules that protect the external data

1. Nothing is scaled, selected, tuned or chosen using hospitals 1 and 2.
2. The external hospitals are evaluated once, with one frozen model.
3. Local updating is a separate question. It never replaces the main external result.

## Deviations

None recorded.
