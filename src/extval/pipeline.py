"""Runs the study described by a config file, from images to report."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from . import __version__, failure, features, model, plots, report
from .bootstrap import cluster_bootstrap
from .data import load_metadata, sample_patches
from .metrics import evaluate, prevalence_weights, shift_prevalence
from .recalibrate import local_update_curve, summarise_updates
from .samplesize import required_sample_size
from .synthetic import make_dataset

SUMMARY_METRICS = ["auc", "cal_slope", "oe_ratio"]


def load_config(path):
    with open(path) as handle:
        config = yaml.safe_load(handle)
    development, external = set(config["development_centers"]), set(config["external_centers"])
    if development & external:
        raise ValueError("a hospital cannot be both development and external")
    if config["primary_model"] not in config["models"]:
        raise ValueError("primary_model must be listed in models")
    return config


def verdict(lower, upper, accepted):
    """Compare an interval with a pre-specified range.

    'met' needs the whole interval inside the range. An interval that merely
    overlaps the range is inconclusive: the data cannot settle the question.
    """
    low, high = accepted
    if np.isnan(lower) or np.isnan(upper):
        return "not estimable"
    if lower >= low and upper <= high:
        return "met"
    if upper < low or lower > high:
        return "not met"
    return "inconclusive"


def validate_group(df, prob, config):
    return cluster_bootstrap(
        df.tumor.to_numpy(),
        df[prob].to_numpy(),
        df.patient.to_numpy(),
        config["n_boot"],
        config["seed"],
    )


def run(config_path):
    config = load_config(config_path)
    synthetic, seed = config["synthetic"], config["seed"]
    out = Path(config["output_dir"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if synthetic:
        make_dataset(config["data_dir"], seed=seed)

    # 1. Data. Hospitals are separated before anything is learned.
    df = load_metadata(config["data_dir"], check_official=not synthetic)
    df = sample_patches(df, config["patches_per_center"], seed)
    development = df.center.isin(config["development_centers"]).to_numpy()
    external = df.center.isin(config["external_centers"]).to_numpy()
    assert not set(df.patient[development]) & set(df.patient[external])
    y, patients = df.tumor.to_numpy(), df.patient.to_numpy()
    cohort = (
        df.groupby("center")
        .agg(
            patients=("patient", "nunique"),
            slides=("slide", "nunique"),
            patches=("tumor", "size"),
            prevalence=("tumor", "mean"),
        )
        .reset_index()
    )
    cohort.insert(
        1,
        "role",
        np.where(cohort.center.isin(config["development_centers"]), "development", "external"),
    )
    cohort.to_csv(out / "cohort.csv", index=False)

    # 2. Models. Internal predictions are out-of-fold by patient; external
    #    predictions come from one model, frozen after development.
    fitted = {}
    for kind in config["models"]:
        print(f"[{kind}] extracting features")
        X = features.extract(
            df,
            kind,
            Path(config["data_dir"]) / "cache",
            config["pretrained"],
            config["batch_size"],
            config["workers"],
        )
        print(f"[{kind}] training")
        p = np.full(len(df), np.nan)
        p[development] = model.internal_predictions(
            X[development], y[development], patients[development]
        )
        final = model.fit(X[development], y[development], patients[development])
        p[external] = final.predict_proba(X[external])[:, 1]
        df[f"p_{kind}"] = p
        fitted[kind] = final.best_params_
        joblib.dump(final.best_estimator_, out / f"model_{kind}.joblib")

    # 3. Performance with patient-level uncertainty.
    groups = {"Internal (out-of-fold)": development}
    groups |= {
        f"External: hospital {c}": (df.center == c).to_numpy() for c in config["external_centers"]
    }
    tables = []
    for kind in config["models"]:
        for name, mask in groups.items():
            print(f"[{kind}] validating {name}")
            table = validate_group(df[mask], f"p_{kind}", config)
            table.insert(0, "group", name)
            table.insert(0, "model", kind)
            tables.append(table)
    performance = pd.concat(tables, ignore_index=True)
    performance.to_csv(out / "performance.csv", index=False)

    primary = config["primary_model"]
    prob = f"p_{primary}"
    main = performance[performance.model == primary]

    # 4. Pre-specified acceptance criteria, external hospitals only.
    checks = []
    for name in list(groups)[1:]:
        for metric, accepted in config["acceptance"].items():
            row = main[(main.group == name) & (main.metric == metric)].iloc[0]
            checks.append(
                {
                    "group": name,
                    "metric": metric,
                    "accepted_low": accepted[0],
                    "accepted_high": accepted[1],
                    "estimate": row.estimate,
                    "lower": row.lower,
                    "upper": row.upper,
                    "verdict": verdict(row.lower, row.upper, accepted),
                }
            )
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "acceptance.csv", index=False)

    # 5. Was the study large enough? 6. Does local updating help? 7. Prevalence.
    sizes, updates, scenario, decision = [], [], [], {}
    source, target = float(y[development].mean()), config["target_prevalence"]
    for name in list(groups)[1:]:
        part = df[groups[name]]
        yy, pp = part.tumor.to_numpy(), part[prob].to_numpy()
        value = main[(main.group == name) & (main.metric == "auc")].estimate.iloc[0]
        sizes.append({"group": name, **required_sample_size(yy, pp, part.patient, value)})
        curve = local_update_curve(
            yy, pp, part.patient.to_numpy(), config["update_sizes"], config["update_repeats"], seed
        )
        summary = summarise_updates(curve)
        summary.insert(0, "group", name)
        updates.append(summary)
        weights = prevalence_weights(yy, target)
        corrected = shift_prevalence(pp, source, target)
        for label, q in (("unchanged", pp), ("prevalence-corrected", corrected)):
            scores = evaluate(yy, q, weights)
            scenario.append(
                {
                    "group": name,
                    "predictions": label,
                    **{k: scores[k] for k in ("oe_ratio", "ici", "brier", "auc")},
                }
            )
        decision[name] = (yy, corrected, weights)
    sizes, updates = pd.DataFrame(sizes), pd.concat(updates, ignore_index=True)
    scenario = pd.DataFrame(scenario)
    sizes.to_csv(out / "sample_size.csv", index=False)
    updates.to_csv(out / "local_updating.csv", index=False)
    scenario.to_csv(out / "prevalence_scenario.csv", index=False)

    # 8. Failure analysis and image shift.
    outside = df[external].copy()
    slides = failure.by_group(outside, "slide", prob)
    slides = slides.merge(outside[["slide", "center", "patient"]].drop_duplicates(), on="slide")
    slides.to_csv(out / "slides.csv", index=False)
    errors = failure.confident_errors(outside, prob)
    errors.drop(columns="path").to_csv(out / "confident_errors.csv", index=False)
    simple = features.extract(
        df, "handcrafted", Path(config["data_dir"]) / "cache", config["pretrained"]
    )
    moved = failure.feature_shift(
        simple, features.HANDCRAFTED, df.center, config["development_centers"]
    )
    moved.to_csv(out / "feature_shift.csv")

    # 9. Figures, predictions, report.
    figures = out / "figures"
    data = {n: (y[m], df.loc[m, prob].to_numpy(), patients[m]) for n, m in groups.items()}
    plots.calibration(data, figures / "calibration.png", synthetic, min(200, config["n_boot"]))
    plots.forest(
        main[main.metric.isin(SUMMARY_METRICS)],
        config["acceptance"],
        figures / "forest.png",
        synthetic,
    )
    plots.updating(updates, figures / "local_updating.png", synthetic)
    plots.decision_curve(decision, target, figures / "decision_curve.png", synthetic)
    plots.shift(moved, figures / "feature_shift.png", synthetic)
    plots.montage(errors, prob, figures / "confident_errors.png", synthetic)
    df.drop(columns="path").to_csv(out / "predictions.csv.gz", index=False)
    run_info = {
        "extval": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "chosen_penalty": fitted,
        "config": config,
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2))
    report.write(out, config, cohort, performance, checks, sizes, updates, scenario, slides)
    print(f"Done. Open {out / 'RESULTS.md'}")
    return out
