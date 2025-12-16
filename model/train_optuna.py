import json
import optuna
import numpy as np
import lightgbm as lgbm
from config.settings import CFG
from lightgbm import LGBMRegressor
from lightgbm.callback import early_stopping, log_evaluation

_LGBM_DETERMINISTIC = dict(
    deterministic=True,
    force_row_wise=True,
    num_threads=1,
    random_state=CFG.SEED,
    seed=CFG.SEED,
    bagging_seed=CFG.SEED,
    feature_fraction_seed=CFG.SEED,
    data_random_seed=CFG.SEED,
)

def tune_lgbm(Xtr, Ytr, Xva, Yva, base_params=None, n_trials=60, seed=42):
    if base_params is None:
        base_params = {}

    ytr = Ytr
    yva = Yva

    def objective(trial: optuna.Trial):
        params = dict(base_params)
        params.update(_LGBM_DETERMINISTIC)

        params.update(
            num_leaves=trial.suggest_int("num_leaves", 31, 255),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
            max_depth=trial.suggest_int("max_depth", -1, 12),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
            min_split_gain=trial.suggest_float("min_split_gain", 0.0, 1.0),
            bagging_freq=trial.suggest_int("bagging_freq", 0, 10),
            feature_fraction=trial.suggest_float("feature_fraction", 0.6, 1.0),
            extra_trees=trial.suggest_categorical("extra_trees", [True, False]),
            max_bin=trial.suggest_int("max_bin", 64, 512),
            path_smooth=trial.suggest_float("path_smooth", 0.0, 1.0),
            verbose=-1,
            silent=True
        )

        m = LGBMRegressor(**params)
        m.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            eval_metric="rmse",
            callbacks=[early_stopping(200, verbose=False), 
                        log_evaluation(0)]
        )
        pred = m.predict(Xva)
        rmse = float(np.sqrt(((yva - pred) ** 2).mean()))
        return rmse

    study = optuna.create_study(
        direction="minimize", 
        sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = dict(base_params)
    best.update(study.best_params)
    return best, study


def save_best_params(path: str, params: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
