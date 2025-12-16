import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from config.settings import CFG

_DETERMINISTIC = dict(
    deterministic=True,
    force_row_wise=True,
    num_threads=1,
    random_state=CFG.SEED,
    seed=CFG.SEED,
    bagging_seed=CFG.SEED,
    feature_fraction_seed=CFG.SEED,
    data_random_seed=CFG.SEED,
)

class SingleStepLGBM:
    def __init__(self, params: dict | None = None):
        base = dict(n_estimators=500, **_DETERMINISTIC)
        if params: base.update(params)
        self.model = LGBMRegressor(**base)
        self.feature_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **fit_kwargs):
        self.feature_cols = list(X.columns)
        self.model.fit(X, y, **fit_kwargs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_cols])