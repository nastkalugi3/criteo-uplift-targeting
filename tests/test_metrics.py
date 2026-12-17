"""Metrics: known answers, agreement with scikit-uplift, effect of the weights."""

import numpy as np
import pytest
from sklift.metrics import qini_auc_score

from uplift_criteo.metrics import Ranking, bootstrap, ipw_weights, qini


@pytest.fixture
def experiment():
    """Half of the users are persuadable: +20 points; the others do not react."""
    rng = np.random.default_rng(0)
    n = 60_000
    segment = rng.integers(0, 2, n)
    t = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.1 + 0.2 * segment * t).astype(int)
    return segment, t, y, rng


def test_matches_scikit_uplift(experiment):
    segment, t, y, rng = experiment
    score = segment + rng.normal(0, 1, len(y))
    assert qini(y, t, score) == pytest.approx(qini_auc_score(y, score, t), abs=1e-9)


def test_random_score_is_near_zero_and_truth_is_positive(experiment):
    segment, t, y, rng = experiment
    assert abs(qini(y, t, rng.random(len(y)))) < 0.03
    assert qini(y, t, segment) > 0.1


def test_gain_equals_known_effect(experiment):
    segment, t, y, _ = experiment
    # Targeting exactly the persuadable half: 0.5 of users times 0.2 extra visits.
    gain = Ranking(y, t, segment).gain_per_user(segment.mean())
    assert gain == pytest.approx(0.1, abs=0.01)


def test_unit_weights_change_nothing(experiment):
    segment, t, y, _ = experiment
    assert qini(y, t, segment, np.ones(len(y))) == pytest.approx(qini(y, t, segment))


def test_ipw_removes_confounding():
    """No true effect, but active users are treated more often."""
    rng = np.random.default_rng(1)
    n = 400_000
    active = rng.integers(0, 2, n)
    e = 0.75 + 0.15 * active
    t = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < 0.05 + 0.2 * active).astype(int)
    ranking = Ranking(y, t, rng.random(n))
    assert ranking.gain_per_user(1.0) > 0.015
    assert abs(ranking.gain_per_user(1.0, ipw_weights(t, e))) < 0.004


def test_bootstrap_first_row_is_point_estimate(experiment):
    segment, t, y, _ = experiment
    out = bootstrap(y, t, {"a": segment, "b": -segment}, n_boot=5)
    assert out["qini"].shape == (6, 2)
    assert out["qini"][0, 0] == pytest.approx(qini(y, t, segment))
    assert (out["qini"][:, 0] > out["qini"][:, 1]).all()
