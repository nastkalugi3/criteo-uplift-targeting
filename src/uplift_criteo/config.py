"""Paths, columns and constants shared by all steps."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "criteo.csv.gz"
PARQUET = ROOT / "data" / "criteo.parquet"
SCORES = ROOT / "data" / "scores.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
N_ROWS = 13_979_592

FEATURES = [f"f{i}" for i in range(12)]
TREATMENT = "treatment"
OUTCOME = "visit"
SEED = 42
BUDGETS = (0.1, 0.2, 0.3)

# One parameter set for every learner: the comparison is about the learner, not about
# who got more tuning. Large leaves because the effect is small compared with noise.
LGBM = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 2000,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "max_bin": 255,
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 2,
}
MAX_TREES = 600
EARLY_STOPPING = 30
