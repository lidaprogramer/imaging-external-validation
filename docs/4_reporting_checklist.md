# Reporting checklist

A working list of topics that TRIPOD+AI asks authors to report, and where each one is covered. It
paraphrases the topics and does not replace the official checklist.

| Topic | Where | Status |
|---|---|---|
| Purpose and intended use | README | Demonstration only |
| Data source and dates | `3_data_and_limitations.md` | Source yes; scan dates not in the metadata |
| Participants and settings | `cohort.csv` | Counts only; no demographics available |
| Outcome definition | `1_protocol.md` | Yes |
| Predictors | `features.py` | Yes |
| Sample size | `sample_size.csv` | Yes, with a clustering correction |
| Missing data | Loader checks | No missing images or labels expected |
| Model building and tuning | `model.py`, `1_protocol.md` | Yes |
| Performance measures | `2_methods.md` | Yes |
| Differences between development and external data | `feature_shift.csv` | Image features only |
| Model updating | `local_updating.csv` | Yes |
| Fairness | - | **Not possible** with this dataset |
| Limitations | `3_data_and_limitations.md` | Yes |
| Code and data availability | README | Yes |
| Patient and public involvement | - | None |
