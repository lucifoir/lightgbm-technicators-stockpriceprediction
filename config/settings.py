from dataclasses import dataclass
from datetime import datetime
from enum import Enum

class Scenario(str, Enum):
    basic = "basic"
    tuned = "tuned"
    single_it = "single_it"
    combo_it = "combo_it"

@dataclass
class Config:
    TICKER: str = "NVDA"
    DATE_START: str = "2020-01-01"
    DATE_END: str = "2025-01-01"

    SEED: int = 42
    REPRO_MODE: bool = False
    BEST_PARAMS_FILE: str = "artifacts/old/best_params.json"

    HORIZON: int = 1
    RANDOM_STATE: int = SEED

    SCALE_NUMERIC: bool = True

    TRAIN_FRAC: float = 0.64
    VALID_FRAC: float = 0.16

    SCENARIO: Scenario = Scenario.basic
    SINGLE_IT: str | None = None

    N_TRIALS: int = 50

    ARTIFACT_DIR: str = "artifacts"
    RESULTS_DIR: str = "results"

    BASELINE_FEATURES: tuple[str, ...] = ("lag_1", "lag_3", "lag_7")

CFG = Config()