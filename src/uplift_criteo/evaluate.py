"""Step 2: choose a model on validation, open the test set once, write the results."""

import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as cfg
from .metrics import Ranking, bootstrap, interval, ipw_weights, qini

log = logging.getLogger(__name__)

CANDIDATES = ["response", "s", "t", "x", "dr", "random"]
VALUE_RATIOS = (20, 50, 100, 200)
GRID = np.round(np.arange(0.01, 1.0001, 0.01), 2)


def add_random(frame: pd.DataFrame) -> pd.DataFrame:
    """A score that knows nothing: the floor every model must clear."""
    rng = np.random.default_rng(cfg.SEED)
    return frame.assign(random=rng.random(len(frame)))


def average_effect(frame: pd.DataFrame) -> dict:
    """Average effect on visits: naive, propensity-weighted and doubly robust."""
    t, y, e = frame.treatment.to_numpy(), frame.visit.to_numpy(), frame.propensity
    naive = y[t == 1].mean() - y[t == 0].mean()
    se_naive = np.sqrt(
        y[t == 1].var() / (t == 1).sum() + y[t == 0].var() / (t == 0).sum()
    )
    w = ipw_weights(t, e.to_numpy())
    ipw = np.average(y[t == 1], weights=w[t == 1]) - np.average(
        y[t == 0], weights=w[t == 0]
    )
    dr = frame.dr_effect.mean()
    se_dr = frame.dr_effect.std() / np.sqrt(len(frame))
    return {
        "naive": [naive, naive - 1.96 * se_naive, naive + 1.96 * se_naive],
        "ipw": [ipw],
        "doubly_robust": [dr, dr - 1.96 * se_dr, dr + 1.96 * se_dr],
        "propensity_auc": roc_auc_score(t, e),
        "propensity_range": [float(e.min()), float(e.max())],
    }


def best_budget(gain: np.ndarray, value_ratio: float) -> float:
    """Share of users that maximises profit; 0 means do not send at all."""
    profit = value_ratio * gain - GRID
    return float(GRID[profit.argmax()]) if profit.max() > 0 else 0.0


def deciles(frame: pd.DataFrame, score: str, w: np.ndarray) -> pd.DataFrame:
    """Predicted vs measured effect in ten equal groups of users, best first."""
    rank = frame[score].rank(method="first", ascending=False)
    group = np.ceil(rank / len(frame) * 10).astype(int)
    rows = []
    for g in range(1, 11):
        part = (group == g).to_numpy()
        t, y, wp = frame.treatment[part], frame.visit[part], w[part]
        rows.append(
            {
                "decile": g,
                "predicted_pp": 100 * frame[score][part].mean(),
                "measured_pp": 100
                * (
                    np.average(y[t == 1], weights=wp[t == 1])
                    - np.average(y[t == 0], weights=wp[t == 0])
                ),
                "visit_without_message_pct": 100
                * np.average(y[t == 0], weights=wp[t == 0]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Run the step."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    scores = add_random(pd.read_parquet(cfg.SCORES))
    valid = scores[scores.split == "valid"].reset_index(drop=True)
    test = scores[scores.split == "test"].reset_index(drop=True)
    out: dict = {"rows": {"valid": len(valid), "test": len(test)}}

    # Selection uses validation only.
    w_val = ipw_weights(valid.treatment.to_numpy(), valid.propensity.to_numpy())
    out["valid_qini_ipw"] = {
        m: qini(valid.visit, valid.treatment, valid[m], w_val) for m in CANDIDATES
    }
    chosen = max((m for m in CANDIDATES if m != "random"), key=out["valid_qini_ipw"].get)
    out["chosen"] = chosen
    gains_val = {
        m: Ranking(valid.visit, valid.treatment, valid[m]).gain_curve(GRID, w_val)
        for m in ("response", chosen)
    }
    budgets = {
        f"{m}@{v}": best_budget(gains_val[m], v) for m in gains_val for v in VALUE_RATIOS
    }
    out["budgets_from_valid"] = budgets
    log.info("chosen on validation: %s; budgets %s", chosen, budgets)

    # The test set is opened from here on, once.
    t, y = test.treatment.to_numpy(), test.visit.to_numpy()
    w = ipw_weights(t, test.propensity.to_numpy())
    out["average_effect"] = average_effect(test)
    all_budgets = tuple(
        sorted(set(cfg.BUDGETS) | {1.0} | {b for b in budgets.values() if b})
    )
    boot = bootstrap(y, t, {m: test[m] for m in CANDIDATES}, w, all_budgets)
    out["test_qini_plain"] = {m: qini(y, t, test[m]) for m in CANDIDATES}
    table = {}
    for i, m in enumerate(CANDIDATES):
        table[m] = {k: [v[0, i], *interval(v[1:, i])] for k, v in boot.items()}
    out["test"] = table
    ref = CANDIDATES.index("response")
    out["paired_vs_response"] = {
        m: {
            k: [v[0, i] - v[0, ref], *interval(v[1:, i] - v[1:, ref])]
            for k, v in boot.items()
        }
        for i, m in enumerate(CANDIDATES)
        if m != "response"
    }
    profit = {}
    for v in VALUE_RATIOS:
        row = {"send_to_all": 1000 * (v * table[chosen][f"gain@{1.0:.0%}"][0] - 1)}
        for m in ("response", chosen):
            b = budgets[f"{m}@{v}"]
            if b == 0:
                row[m] = [0.0, 0.0, 0.0, 0.0]
                continue
            g = boot[f"gain@{b:.0%}"][:, CANDIDATES.index(m)]
            row[m] = [b, 1000 * (v * g[0] - b), *(1000 * (v * np.array(interval(g)) - b))]
        profit[v] = row
    out["profit_per_1000"] = profit

    conv = bootstrap(
        test.conversion.to_numpy(), t, {m: test[m] for m in CANDIDATES}, w, cfg.BUDGETS
    )
    out["test_conversion_qini"] = {
        m: [conv["qini"][0, i], *interval(conv["qini"][1:, i])]
        for i, m in enumerate(CANDIDATES)
    }

    # Placebo: only control users, a fake 85% "treatment". Nothing real to find.
    control = test[test.treatment == 0].reset_index(drop=True)
    fake = (np.random.default_rng(cfg.SEED).random(len(control)) < 0.85).astype(int)
    plac = bootstrap(
        control.visit.to_numpy(), fake, {chosen: control[chosen]}, n_boot=200
    )
    out["placebo_qini"] = [plac["qini"][0, 0], *interval(plac["qini"][1:, 0])]

    for m in ("response", chosen):
        deciles(test, m, w).to_csv(cfg.REPORTS / f"deciles_{m}.csv", index=False)
    curves = {m: Ranking(y, t, test[m]).gain_curve(GRID, w).tolist() for m in CANDIDATES}
    (cfg.REPORTS / "curves.json").write_text(
        json.dumps({"grid": GRID.tolist(), **curves})
    )
    (cfg.REPORTS / "results.json").write_text(json.dumps(out, indent=1, default=float))
    log.info("written %s", cfg.REPORTS / "results.json")


if __name__ == "__main__":
    main()
