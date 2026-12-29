"""The 2025-26 season, scored once to decide whether the CLI adds the back-to-back adjustment.

    uv run python -m nba_predictor.fresh

The rule was fixed before the season was downloaded (issue linked in decision 13): plain Elo
and the adjustment both use the settings already committed, nothing is refitted, and the CLI
switches only if the adjustment's log loss is lower. A second run is refused.
"""

import json
from pathlib import Path

import pandas as pd

from nba_predictor import collect
from nba_predictor.ablation import EloRestAdjustment
from nba_predictor.evaluate import FRESH, TRAIN, bootstrap, metrics, paired_log_loss_difference
from nba_predictor.holdout import run_metadata
from nba_predictor.train import matrix


def main(
    out: Path = Path("reports/fresh_season.json"),
    table: pd.DataFrame | None = None,
    ablation_report: Path = Path("reports/ablation.json"),
) -> dict:
    if out.exists():
        raise RuntimeError(f"{out} exists, so {FRESH} has been scored already")
    if table is None:
        table = pd.read_parquet(collect.data_dir() / "processed" / "features.parquet")
    games = table[table["season"] == FRESH]
    if games.empty:
        raise RuntimeError(f"no {FRESH} games; run `make data games features` first")
    y = games["home_win"].to_numpy()
    plain = games["elo_prob"].to_numpy()
    adjustment = EloRestAdjustment.from_report(ablation_report)
    adjusted = adjustment.predict_proba(matrix(games))[:, 1]
    home_rate = table.loc[table["season"].isin(TRAIN), "home_win"].mean()

    def scored(p) -> dict:
        return {**{k: round(v, 4) for k, v in metrics(y, p).items()}, **bootstrap(y, p)}

    gap = metrics(y, adjusted)["log_loss"] - metrics(y, plain)["log_loss"]
    tired = (games["home_b2b"] != games["away_b2b"]).to_numpy()
    report = {
        "season": FRESH,
        "games": len(games),
        "last_game": f"{games['date'].max():%Y-%m-%d}",
        "games_with_one_tired_team": int(tired.sum()),
        "coefficients": [float(c) for c in adjustment.coef_],
        "plain Elo": scored(plain),
        "Elo + back-to-back adjustment": scored(adjusted),
        "always home": scored([home_rate] * len(games)),
        "adjustment_minus_elo": round(gap, 5),
        "adjustment_minus_elo_95": paired_log_loss_difference(y, adjusted, plain),
        "switch": bool(gap < 0),
        "run": run_metadata(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.part")
    tmp.write_text(json.dumps(report, indent=2, default=float))
    tmp.replace(out)
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
