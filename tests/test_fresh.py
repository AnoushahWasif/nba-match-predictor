import json

import numpy as np
import pandas as pd
import pytest
from test_cli import PARAMS, games

from nba_predictor import ablation, evaluate, features, fresh
from nba_predictor.train import matrix


def table(seed=0):
    parts = [games(days=60, start=f"{s[:4]}-10-20", season=s) for s in ("2018-19", evaluate.FRESH)]
    g = pd.concat(parts, ignore_index=True)
    g["home_win"] = np.random.default_rng(seed).integers(0, 2, len(g))
    g["home_pts"] = np.where(g["home_win"] == 1, 105, 95)
    return features.game_features(g, elo_params=PARAMS)


def saved(tmp_path, home_b2b=-0.1, away_b2b=0.2, intercept=0.0):
    path = tmp_path / "ablation.json"
    coefficients = {"intercept": intercept, "home_b2b": home_b2b, "away_b2b": away_b2b}
    path.write_text(json.dumps({"sets": {ablation.ADJUSTED: {"coefficients": coefficients}}}))
    return path


def test_the_fresh_season_is_scored_once_with_the_committed_coefficients(tmp_path):
    out, coefficients = tmp_path / "fresh.json", saved(tmp_path)
    report = fresh.main(out, table(), coefficients)
    assert report["games"] == 120 and report["season"] == "2025-26"
    assert report["coefficients"] == [0.0, -0.1, 0.2]
    assert json.loads(out.read_text())["switch"] == report["switch"]
    with pytest.raises(RuntimeError, match="scored already"):
        fresh.main(out, table(), coefficients)


def test_no_change_means_no_switch(tmp_path):
    report = fresh.main(tmp_path / "f.json", table(), saved(tmp_path, 0, 0))
    assert report["adjustment_minus_elo"] == 0 and report["switch"] is False


def test_the_better_log_loss_decides(tmp_path):
    t = table().assign(home_win=1)  # so any push towards the home side helps
    up = fresh.main(tmp_path / "up.json", t, saved(tmp_path, intercept=0.5))
    down = fresh.main(tmp_path / "down.json", t, saved(tmp_path, intercept=-0.5))
    assert up["switch"] is True and down["switch"] is False


def test_the_fresh_season_is_in_none_of_the_splits():
    assert [len(part) for part in evaluate.split(table())] == [120, 0, 0]


def test_a_missing_season_is_an_error(tmp_path):
    t = table()
    with pytest.raises(RuntimeError, match="make data"):
        fresh.main(tmp_path / "f.json", t[t["season"] != evaluate.FRESH], saved(tmp_path))


def test_coefficients_that_are_not_numbers_are_refused(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        ablation.EloRestAdjustment.from_report(saved(tmp_path, home_b2b=float("nan")))


def test_the_committed_report_loads():
    from pathlib import Path

    path = Path(__file__).parent.parent / "reports" / "ablation.json"
    model = ablation.EloRestAdjustment.from_report(path)
    assert model.coef_.tolist() == [-0.0133, -0.1388, 0.2304]
    assert model.predict_proba(matrix(table())).shape == (240, 2)
