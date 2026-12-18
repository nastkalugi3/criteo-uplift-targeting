"""Step 3: figures for the README, built from reports/*.json and *.csv only."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as cfg  # noqa: E402

plt.rcParams["font.family"] = "Inter"
ACCENT, BASE, GREY, INK, MUTED = "#1f6fd1", "#6b6b6b", "#c9c9c9", "#1a1a1a", "#6b6b6b"
NAMES = {
    "s": "S-learner",
    "t": "T-learner",
    "x": "X-learner",
    "dr": "DR-learner",
    "response": "Response model",
    "random": "Random",
}
SOURCE = "Data: Criteo Uplift v2.1 (CC BY-NC-SA 4.0), test split, propensity-weighted."


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)


def _title(fig, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.96, title, fontsize=14, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.text(0.02, 0.015, SOURCE, fontsize=8.5, color=MUTED)


def gain_curves(res: dict, curves: dict) -> None:
    """Extra visits per 100,000 users against the share of users who get the message."""
    chosen = res["chosen"]
    grid = 100 * np.r_[0, curves["grid"]]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(top=0.8, bottom=0.17, left=0.1, right=0.83)
    order = [m for m in ("t", "x", "dr", "random") if m != chosen]
    for m in order + ["response", chosen]:
        y = 1e5 * np.r_[0, curves[m]]
        color = ACCENT if m == chosen else (BASE if m == "response" else GREY)
        width = 2.6 if m == chosen else (2 if m == "response" else 1.3)
        style = ":" if m == "random" else "-"
        ax.plot(grid, y, color=color, lw=width, ls=style)
    labels = {chosen: (10, 9.6, 640, "right"), "response": (10, 13, 520, "left")}
    labels["random"] = (60, 61, 380, "left")
    for m, (_, x_text, y_text, align) in labels.items():
        ax.text(
            x_text,
            y_text,
            NAMES[m],
            color=ACCENT if m == chosen else BASE,
            fontsize=10.5,
            weight="bold" if m == chosen else "normal",
            ha=align,
        )
    ax.axvline(10, color=GREY, lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Users who get the message, % (best first)", color=MUTED)
    ax.set_ylabel("Extra visits per 100,000 users", color=MUTED)
    _style(ax)
    g = res["test"][chosen]["gain@10%"][0] * 1e5
    r = res["test"]["response"]["gain@10%"][0] * 1e5
    all_ = res["test"][chosen]["gain@100%"][0] * 1e5
    _title(
        fig,
        f"With a 10% budget the {NAMES[chosen]} finds {g / r - 1:.0%} more extra visits",
        f"{g:.0f} vs {r:.0f} per 100,000 users for the response model; messaging everyone"
        f" gives {all_:.0f}. Grey: T-, X-, DR-learners",
    )
    fig.savefig(cfg.FIGURES / "gain_curves.png", dpi=150)


def calibration(res: dict) -> None:
    """Predicted vs measured effect by decile of the chosen model."""
    chosen = res["chosen"]
    d = pd.read_csv(cfg.REPORTS / f"deciles_{chosen}.csv")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(top=0.8, bottom=0.17, left=0.1, right=0.97)
    x = d.decile.to_numpy()
    ax.bar(x, d.measured_pp, width=0.62, color=ACCENT, label="measured")
    ax.scatter(x, d.predicted_pp, color=INK, zorder=3, s=36, label="predicted")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(x, [f"{i}" for i in x])
    ax.set_xlabel("Decile of predicted effect (1 = highest)", color=MUTED)
    ax.set_ylabel("Effect on visit probability, pp", color=MUTED)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    _style(ax)
    top = d.measured_pp.iloc[0]
    _title(
        fig,
        f"The top decile gains {top:.1f} pp; most of the others barely react",
        f"{NAMES[chosen]}: bars are treated minus control in the decile,"
        " dots the model's average prediction",
    )
    fig.savefig(cfg.FIGURES / "deciles.png", dpi=150)


def main() -> None:
    """Run the step."""
    res = json.loads((cfg.REPORTS / "results.json").read_text())
    curves = json.loads((cfg.REPORTS / "curves.json").read_text())
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    gain_curves(res, curves)
    calibration(res)


if __name__ == "__main__":
    main()
