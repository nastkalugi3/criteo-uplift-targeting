"""The evaluation step runs end to end on a small synthetic score file."""

import json

import numpy as np
import pandas as pd

from uplift_criteo import config as cfg
from uplift_criteo import evaluate
from uplift_criteo.evaluate import best_budget


def test_best_budget_stops_when_messages_do_not_pay():
    gain = np.full(len(evaluate.GRID), 0.001)
    assert best_budget(gain, 10) == 0.0
    assert best_budget(np.minimum(evaluate.GRID, 0.3) * 0.1, 50) == 0.3


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 40_000
    effect = rng.random(n) * 0.1
    t = (rng.random(n) < 0.85).astype(int)
    frame = pd.DataFrame(
        {
            "split": np.where(rng.random(n) < 0.4, "valid", "test"),
            "treatment": t,
            "visit": (rng.random(n) < 0.05 + effect * t).astype(int),
            "conversion": (rng.random(n) < 0.01).astype(int),
            "propensity": np.full(n, 0.85),
            "response": rng.random(n),
            "s": effect + rng.normal(0, 0.01, n),
            "t": effect + rng.normal(0, 0.03, n),
            "x": effect,
            "dr": rng.random(n),
            "mu0": np.full(n, 0.05),
            "dr_effect": effect,
        }
    )
    frame.to_parquet(tmp_path / "scores.parquet")
    monkeypatch.setattr(cfg, "SCORES", tmp_path / "scores.parquet")
    monkeypatch.setattr(cfg, "REPORTS", tmp_path)
    evaluate.main()
    out = json.loads((tmp_path / "results.json").read_text())
    assert out["chosen"] == "x"
    low, high = out["placebo_qini"][1:]
    assert low < 0 < high
    assert out["test"]["x"]["qini"][0] > out["test"]["random"]["qini"][0]
