"""Step 1: build the data, train all candidates, save scores of validation and test."""

import logging
import time

import pandas as pd

from . import config as cfg
from . import data
from .learners import UpliftModels

log = logging.getLogger(__name__)


def main() -> None:
    """Run the step."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.time()
    data.download()
    data.build_parquet()
    x, t, y = data.load("train")
    x_val, t_val, y_val = data.load("valid")
    log.info("train %s, valid %s", x.shape, x_val.shape)
    models = UpliftModels().fit(
        x, t, y[cfg.OUTCOME].to_numpy(), x_val, t_val, y_val[cfg.OUTCOME].to_numpy()
    )
    cfg.MODELS.mkdir(exist_ok=True)
    for name, booster in models.m.items():
        booster.save_model(cfg.MODELS / f"{name}.txt")
    del x
    parts = []
    for split in ("valid", "test"):
        x, t, y = data.load(split)
        frame = pd.DataFrame(models.predict(x)).assign(
            split=split,
            treatment=t,
            visit=y["visit"],
            conversion=y["conversion"],
            dr_effect=models.pseudo_effect(x, t, y[cfg.OUTCOME].to_numpy()),
        )
        parts.append(frame)
    pd.concat(parts, ignore_index=True).to_parquet(cfg.SCORES)
    log.info("done in %.0f min", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
