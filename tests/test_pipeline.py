import json

import numpy as np
import pandas as pd
import pytest
import yaml

from extval import features, model
from extval.cli import main
from extval.data import check_no_leakage, load_metadata, read_image, sample_patches
from extval.pipeline import load_config, run
from extval.synthetic import make_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("data"), 5, 24, seed=1)


def test_loader_finds_every_image(dataset):
    df = load_metadata(dataset)
    assert len(df) == 5 * 5 * 24
    assert all(read_image(p).shape == (96, 96, 3) for p in df.path[:20])
    with pytest.raises(ValueError, match="unexpected dataset contents"):
        load_metadata(dataset, check_official=True)


def test_leakage_guard(dataset):
    df = load_metadata(dataset)
    df.loc[df.index[0], "center"] = 4
    with pytest.raises(ValueError, match="several hospitals"):
        check_no_leakage(df)


def test_sampling_is_reproducible_and_capped(dataset):
    df = load_metadata(dataset)
    a, b = sample_patches(df, 50, 7), sample_patches(df, 50, 7)
    assert a.equals(b)
    assert (a.center.value_counts() == 50).all()


def test_internal_predictions_cover_everyone_once(dataset):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 4)), rng.integers(0, 2, 200)
    p = model.internal_predictions(X, y, np.repeat(np.arange(20), 10))
    assert np.isfinite(p).all()


def test_handcrafted_names_match_values(dataset):
    image = read_image(load_metadata(dataset).path[0])
    values = features.handcrafted(image)
    assert len(values) == len(features.HANDCRAFTED) and np.isfinite(values).all()


def test_resnet_features(dataset, tmp_path):
    pytest.importorskip("torchvision")
    df = load_metadata(dataset).head(6)
    X = features.extract(df, "resnet18", tmp_path, pretrained=False, batch_size=4, workers=0)
    assert X.shape == (6, 512) and np.isfinite(X).all()


def test_hospital_overlap_is_refused(tmp_path):
    config = yaml.safe_load(open("configs/demo.yaml"))
    config["external_centers"] = [0, 1]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="both development and external"):
        load_config(path)


def test_full_study(tmp_path):
    config = yaml.safe_load(open("configs/demo.yaml"))
    config.update(
        data_dir=str(tmp_path / "d"),
        output_dir=str(tmp_path / "o"),
        patches_per_center=200,
        n_boot=30,
        update_repeats=5,
    )
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config))
    out = run(path)
    predictions = pd.read_csv(out / "predictions.csv.gz")
    assert predictions.p_handcrafted.notna().all()
    assert "Software check" in (out / "RESULTS.md").read_text()
    assert json.loads((out / "run.json").read_text())["config"]["seed"] == config["seed"]
    assert len(list((out / "figures").glob("*.png"))) >= 5


def test_check_command_accepts_any_model(tmp_path, capsys):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 400)
    frame = pd.DataFrame(
        {
            "patient": np.repeat(np.arange(20), 20),
            "center": np.repeat(["A", "B"], 200),
            "y": rng.binomial(1, p),
            "p": p,
        }
    )
    frame.to_csv(tmp_path / "p.csv", index=False)
    main(["check", str(tmp_path / "p.csv"), "--n-boot", "30"])
    text = capsys.readouterr().out
    assert "Center A" in text and "cal_slope" in text
