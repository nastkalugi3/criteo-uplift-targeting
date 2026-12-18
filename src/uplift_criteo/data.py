"""Download, split and load the dataset."""

import hashlib
import logging
import urllib.request

import duckdb
import numpy as np
import pandas as pd

from . import config as cfg

log = logging.getLogger(__name__)


def download() -> None:
    """Download the official file (311 MB) and verify its checksum."""
    cfg.RAW.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.RAW.exists():
        log.info("downloading %s", cfg.URL)
        urllib.request.urlretrieve(cfg.URL, cfg.RAW)
    digest = hashlib.sha256()
    with cfg.RAW.open("rb") as file:
        while chunk := file.read(1 << 22):
            digest.update(chunk)
    if digest.hexdigest() != cfg.SHA256:
        raise ValueError("unexpected checksum: the file is damaged or has changed")


def build_parquet() -> None:
    """Convert to parquet and add `split`, a function of the features only.

    Rows with the same 12 features always get the same split, so a user profile seen in
    training can never be scored again in the test set.
    """
    vector = ", ".join(cfg.FEATURES)
    con = duckdb.connect()
    con.execute("SET memory_limit = '4GB'")
    con.execute(f"""
        COPY (
            WITH bucketed AS (
                SELECT *, CAST('0x' || left(md5(concat_ws('|', {vector})), 8)
                               AS UBIGINT) % 100 AS bucket
                FROM read_csv('{cfg.RAW}')
            )
            SELECT * EXCLUDE (bucket),
                   CASE WHEN bucket < 50 THEN 'train'
                        WHEN bucket < 70 THEN 'valid'
                        ELSE 'test' END AS split
            FROM bucketed
        ) TO '{cfg.PARQUET}' (FORMAT parquet)
    """)
    n_rows = con.sql(f"SELECT count(*) FROM '{cfg.PARQUET}'").fetchall()[0][0]
    if n_rows != cfg.N_ROWS:
        raise ValueError(f"expected {cfg.N_ROWS} rows, got {n_rows}")


def load(split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return features (float32), treatment and outcomes of one split."""
    frame = duckdb.sql(
        f"SELECT {', '.join(cfg.FEATURES)}, treatment, visit, conversion "
        f"FROM '{cfg.PARQUET}' WHERE split = '{split}'"
    ).fetchnumpy()
    x = np.column_stack([frame[f].astype(np.float32) for f in cfg.FEATURES])
    t = frame["treatment"].astype(np.int8)
    y = pd.DataFrame({c: frame[c].astype(np.int8) for c in ("visit", "conversion")})
    return x, t, y
