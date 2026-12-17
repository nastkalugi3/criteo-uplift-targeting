"""Propensity model and five ways to rank users, all on LightGBM."""

import logging

import lightgbm as lgb
import numpy as np

from . import config as cfg

log = logging.getLogger(__name__)


def fit(x, y, x_val, y_val, objective: str) -> lgb.Booster:
    """Train one booster; validation loss decides the number of trees."""
    train = lgb.Dataset(x, y, free_raw_data=True)
    booster = lgb.train(
        {**cfg.LGBM, "objective": objective},
        train,
        num_boost_round=cfg.MAX_TREES,
        valid_sets=[lgb.Dataset(x_val, y_val, reference=train)],
        callbacks=[lgb.early_stopping(cfg.EARLY_STOPPING, verbose=False)],
    )
    log.info("%s: %d rows, %d trees", objective, len(y), booster.best_iteration)
    return booster


def with_treatment(x: np.ndarray, t) -> np.ndarray:
    """Append treatment (an array or one constant) as the last column."""
    return np.column_stack([x, np.broadcast_to(np.float32(t), len(x))])


class UpliftModels:
    """Fits all candidates on train and scores any other rows.

    response  P(visit); ignores treatment, so it finds active users, not persuadable ones
    s         one model with treatment as a feature; uplift = change when it is switched
    t         separate models for treated and control users; uplift = their difference
    x         models the individual differences left by T, weighted by propensity
    dr        regression on a doubly robust pseudo-effect with cross-fitted models
    """

    def __init__(self) -> None:
        self.m: dict[str, lgb.Booster] = {}

    def fit(self, x, t, y, x_val, t_val, y_val) -> "UpliftModels":
        """Train every component. `*_val` is only used to stop adding trees."""
        m = self.m
        one, one_v = t == 1, t_val == 1
        m["propensity"] = fit(x, t, x_val, t_val, "binary")
        m["response"] = fit(x, y, x_val, y_val, "binary")
        m["s"] = fit(
            with_treatment(x, t), y, with_treatment(x_val, t_val), y_val, "binary"
        )
        m["mu1"] = fit(x[one], y[one], x_val[one_v], y_val[one_v], "binary")
        m["mu0"] = fit(x[~one], y[~one], x_val[~one_v], y_val[~one_v], "binary")

        # X: observed outcome minus what the other group's model expects.
        m["tau1"] = fit(
            x[one],
            y[one] - m["mu0"].predict(x[one]),
            x_val[one_v],
            y_val[one_v] - m["mu0"].predict(x_val[one_v]),
            "regression",
        )
        m["tau0"] = fit(
            x[~one],
            m["mu1"].predict(x[~one]) - y[~one],
            x_val[~one_v],
            m["mu1"].predict(x_val[~one_v]) - y_val[~one_v],
            "regression",
        )
        self._fit_dr(x, t, y, x_val, t_val, y_val)
        return self

    def _fit_dr(self, x, t, y, x_val, t_val, y_val) -> None:
        """Pseudo-effects for a row come from models that did not see this row."""
        fold = np.random.default_rng(cfg.SEED).integers(0, 2, len(y))
        pseudo = np.empty(len(y))
        for k in (0, 1):
            inn, out = fold != k, fold == k
            one, one_v = inn & (t == 1), t_val == 1
            zero = inn & (t == 0)
            mu1 = fit(x[one], y[one], x_val[one_v], y_val[one_v], "binary")
            mu0 = fit(x[zero], y[zero], x_val[~one_v], y_val[~one_v], "binary")
            e = fit(x[inn], t[inn], x_val, t_val, "binary")
            pseudo[out] = doubly_robust(
                y[out],
                t[out],
                mu1.predict(x[out]),
                mu0.predict(x[out]),
                e.predict(x[out]),
            )
        pseudo_val = self.pseudo_effect(x_val, t_val, y_val)
        self.m["dr"] = fit(x, pseudo, x_val, pseudo_val, "regression")

    def pseudo_effect(self, x, t, y) -> np.ndarray:
        """Doubly robust pseudo-effects for rows outside the training set."""
        mu1, mu0, e = (self.m[k].predict(x) for k in ("mu1", "mu0", "propensity"))
        return doubly_robust(y, t, mu1, mu0, e)

    def predict(self, x) -> dict[str, np.ndarray]:
        """Scores of every candidate plus the estimated propensity."""
        m = self.m
        e = m["propensity"].predict(x)
        return {
            "propensity": e,
            "response": m["response"].predict(x),
            "s": m["s"].predict(with_treatment(x, 1))
            - m["s"].predict(with_treatment(x, 0)),
            "t": m["mu1"].predict(x) - m["mu0"].predict(x),
            "x": e * m["tau0"].predict(x) + (1 - e) * m["tau1"].predict(x),
            "dr": m["dr"].predict(x),
            "mu0": m["mu0"].predict(x),
        }


def doubly_robust(y, t, mu1, mu0, e) -> np.ndarray:
    """Unbiased for the effect if either the outcome models or the propensity is right."""
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
