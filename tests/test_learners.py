"""Learners on synthetic data where the true effect is known."""

import numpy as np
import pytest

from uplift_criteo import config as cfg
from uplift_criteo.learners import UpliftModels, doubly_robust


def make(n, seed):
    """Feature 0 drives activity, feature 1 drives the effect."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3), dtype=np.float32)
    effect = 0.3 * x[:, 1]
    t = (rng.random(n) < 0.85).astype(np.int8)
    y = (rng.random(n) < 0.05 + 0.4 * x[:, 0] + effect * t).astype(np.int8)
    return x, t, y, effect


@pytest.fixture(scope="module")
def scores():
    old = cfg.LGBM["min_data_in_leaf"]
    cfg.LGBM["min_data_in_leaf"] = 200
    models = UpliftModels().fit(*make(60_000, 0)[:3], *make(20_000, 1)[:3])
    cfg.LGBM["min_data_in_leaf"] = old
    x, _, _, effect = make(20_000, 2)
    return models.predict(x), effect


@pytest.mark.parametrize("name", ["s", "t", "x", "dr"])
def test_uplift_learners_find_the_effect(scores, name):
    predicted, effect = scores
    assert np.corrcoef(predicted[name], effect)[0, 1] > 0.6
    assert predicted[name].mean() == pytest.approx(effect.mean(), abs=0.04)


def test_response_model_finds_active_users_instead(scores):
    predicted, effect = scores
    corr = [np.corrcoef(predicted[n], effect)[0, 1] for n in ("response", "x")]
    assert corr[0] < corr[1]


def test_doubly_robust_survives_a_wrong_outcome_model():
    _, t, y, effect = make(400_000, 3)
    pseudo = doubly_robust(y, t, 0.0, 0.0, 0.85)
    assert pseudo.mean() == pytest.approx(effect.mean(), abs=0.01)
