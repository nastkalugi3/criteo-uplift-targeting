"""Uplift metrics with optional inverse-propensity weights and a paired bootstrap.

Nobody is seen both with and without the message, so there is no per-user truth.
Every metric sorts users by score and compares treated and control users within the top.
"""

import numpy as np


def ipw_weights(t: np.ndarray, propensity: np.ndarray) -> np.ndarray:
    """Stabilised weights: both groups get the same feature mix, sizes barely change."""
    share = t.mean()
    return np.where(t == 1, share / propensity, (1 - share) / (1 - propensity))


class Ranking:
    """Users sorted by score once; every bootstrap replicate only changes the weights."""

    def __init__(self, y: np.ndarray, t: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
        sorted_score = np.asarray(score)[self.order]
        # Tied users cannot be separated, so the curve has a point only where score changes.
        self.ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(sorted_score) - 1]
        self.y = np.asarray(y, dtype=np.float64)[self.order]
        self.t = np.asarray(t, dtype=np.float64)[self.order]

    def cumulative(self, w: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """Cumulative treated and control counts and responders, from the top down."""
        w = np.ones_like(self.y) if w is None else np.asarray(w, dtype=float)[self.order]
        treated, control = w * self.t, w * (1 - self.t)
        return tuple(
            np.r_[0.0, np.cumsum(v)[self.ends]]
            for v in (treated, control, treated * self.y, control * self.y)
        )

    def qini_curve(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Users targeted vs extra responders among the treated ones."""
        n_t, n_c, y_t, y_c = self.cumulative(w)
        ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
        return n_t + n_c, y_t - y_c * ratio

    def gain_per_user(self, budget: float, w: np.ndarray | None = None) -> float:
        """Extra responders per user of the whole base when the top `budget` is targeted."""
        n_t, n_c, y_t, y_c = self.cumulative(w)
        n = n_t + n_c
        i = int(np.searchsorted(n, budget * n[-1]))
        return float((y_t[i] / n_t[i] - y_c[i] / n_c[i]) * n[i] / n[-1])

    def gain_curve(self, grid: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """`gain_per_user` for many budgets."""
        n_t, n_c, y_t, y_c = self.cumulative(w)
        n = n_t + n_c
        i = np.searchsorted(n, np.asarray(grid) * n[-1]).clip(1)
        return (y_t[i] / n_t[i] - y_c[i] / n_c[i]) * n[i] / n[-1]


def _area_above_random(x: np.ndarray, curve: np.ndarray) -> float:
    return float(np.trapezoid(curve, x) - 0.5 * x[-1] * curve[-1])


def perfect_score(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Best possible order: treated responders first, control responders last."""
    return np.asarray(y, dtype=float) * (2 * np.asarray(t, dtype=float) - 1)


def qini(y, t, score, w=None) -> float:
    """Qini coefficient: 0 is random targeting, 1 is the perfect order."""
    model = _area_above_random(*Ranking(y, t, score).qini_curve(w))
    best = _area_above_random(*Ranking(y, t, perfect_score(y, t)).qini_curve(w))
    return model / best


def bootstrap(
    y: np.ndarray,
    t: np.ndarray,
    scores: dict[str, np.ndarray],
    w: np.ndarray | None = None,
    budgets: tuple[float, ...] = (0.1, 0.2, 0.3),
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return {metric: array (1 + n_boot, n_models)}; row 0 is the point estimate.

    Poisson(1) weights imitate resampling users with replacement. All models share the
    weights of a replicate, so rows can be subtracted to get paired differences.
    """
    rng = np.random.default_rng(seed)
    base = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    ranked = [Ranking(y, t, s) for s in scores.values()]
    best = Ranking(y, t, perfect_score(y, t))
    out = {"qini": np.empty((n_boot + 1, len(scores)))}
    out |= {f"gain@{b:.0%}": np.empty((n_boot + 1, len(scores))) for b in budgets}
    for row in range(n_boot + 1):
        weights = base if row == 0 else base * rng.poisson(1.0, len(y))
        top = _area_above_random(*best.qini_curve(weights))
        for col, ranking in enumerate(ranked):
            out["qini"][row, col] = _area_above_random(*ranking.qini_curve(weights)) / top
            gains = ranking.gain_curve(np.array(budgets), weights)
            for budget, gain in zip(budgets, gains, strict=True):
                out[f"gain@{budget:.0%}"][row, col] = gain
    return out


def interval(samples: np.ndarray) -> tuple[float, float]:
    """95% percentile interval."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)
