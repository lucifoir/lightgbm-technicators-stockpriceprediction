from __future__ import annotations
import os, random, json, warnings, joblib
import numpy as np
import pandas as pd
import optuna, logging

from typing import Optional
from datetime import datetime
from config.settings import CFG, Scenario
from features.dataset import build_dataset, feature_columns

from utils.split import time_split
from utils.logger import get_logger
from model.multi_lgbm import SingleStepLGBM
from model.train_optuna import tune_lgbm, save_best_params
from model.evaluate import compute_metrics, save_metrics_json

logger = get_logger("trainer")
warnings.filterwarnings("ignore", category=UserWarning)

def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

seed_everything(CFG.SEED)

def _get_Xy(df: pd.DataFrame, feat_cols: list[str]):
    X = df[feat_cols].copy()
    y = df["y_diff"].copy()
    return X, y

def _reconstruct_close(df_part: pd.DataFrame, pred_diff):
    close_t = df_part["Close"]
    y_pred_close = close_t + pd.Series(pred_diff, index=df_part.index)
    y_true_close = df_part["Close"].shift(-1)
    return y_true_close, y_pred_close

def _safe_metrics(y_true, y_pred):
    df_tmp = pd.concat([y_true, y_pred], axis=1).dropna()
    return compute_metrics(df_tmp.iloc[:,0], df_tmp.iloc[:,1])

def _fit_scale_on_train_and_apply(Xtr, Xva, Xte):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    Xtr_scaled = pd.DataFrame(
        scaler.fit_transform(Xtr),
        index=Xtr.index, columns=Xtr.columns
    )
    Xva_scaled = pd.DataFrame(
        scaler.transform(Xva),
        index=Xva.index, columns=Xva.columns
    )
    Xte_scaled = pd.DataFrame(
        scaler.transform(Xte),
        index=Xte.index, columns=Xte.columns
    )
    return Xtr_scaled, Xva_scaled, Xte_scaled, scaler

def run_experiment(
    scenario: Scenario = CFG.SCENARIO,
    single_it: Optional[str] = CFG.SINGLE_IT,
    n_trials: int = CFG.N_TRIALS,
):
    df = build_dataset(scenario.value if isinstance(scenario, Scenario) else scenario, single_it)
    train, valid, test = time_split(df)

    feat_cols = feature_columns(scenario.value if isinstance(scenario, Scenario) else scenario, single_it)
    print(f"\n🔍 Fitur yang digunakan untuk training ({len(feat_cols)} kolom):")
    for c in feat_cols:
        print(" •", c)
    print()

    Xtr, ytr = _get_Xy(train, feat_cols)
    Xva, yva = _get_Xy(valid, feat_cols)
    Xte, yte = _get_Xy(test,  feat_cols)

    x_scaler = None
    if CFG.SCALE_NUMERIC:
        Xtr, Xva, Xte, x_scaler = _fit_scale_on_train_and_apply(Xtr, Xva, Xte)

    best_params = None
    best_score = None

    base_params = dict(
        deterministic=True,
        force_row_wise=True,
        num_threads=1,
        random_state=CFG.SEED,
        seed=CFG.SEED,
        bagging_seed=CFG.SEED,
        feature_fraction_seed=CFG.SEED,
        data_random_seed=CFG.SEED,
    )

    scenario_name = scenario.value if scenario != Scenario.single_it else f"single_it_{single_it}"
    save_dir = os.path.join(CFG.ARTIFACT_DIR, scenario_name)
    os.makedirs(save_dir, exist_ok=True)

    if scenario == Scenario.tuned and not CFG.REPRO_MODE:
        optuna.logging.set_verbosity(logging.ERROR)
        logger.info("Running Optuna tuning (deterministic TPESampler)…")
        best_params, study = tune_lgbm(
            Xtr, ytr, Xva, yva,
            base_params=base_params,
            n_trials=n_trials,
            seed=CFG.SEED,
        )
        best_score = float(study.best_value)
        best_params_path = os.path.join(save_dir,
                                        f"{datetime.now().strftime('%Y%m%d%H%M%S')}_best_params.json")
        save_best_params(best_params_path, best_params)
        logger.info(f"Best params saved -> {best_params_path}")
        logger.info(f"Best score (RMSE on val diff): {best_score}")
    else:
        if CFG.REPRO_MODE:
            try:
                with open(CFG.BEST_PARAMS_FILE, "r", encoding="utf-8") as f:
                    best_params = json.load(f)
                logger.info(f"Loaded best params from {CFG.BEST_PARAMS_FILE}")
            except Exception as e:
                logger.warning(f"Could not load {CFG.BEST_PARAMS_FILE}: {e}. Using base_params.")
                best_params = base_params
        else:
            best_params = base_params

    model = SingleStepLGBM(params=best_params)
    model.fit(pd.concat([Xtr, Xva]), pd.concat([ytr, yva]))

    model_path = os.path.join(save_dir,
                            f"{datetime.now().strftime('%Y%m%d%H%M%S')}_lgbm_model.pkl")
    joblib.dump(model.model, model_path)

    scaler_path = None
    if x_scaler is not None:
        scaler_path = os.path.join(save_dir,
                            f"{datetime.now().strftime('%Y%m%d%H%M%S')}_scaler.pkl")
        joblib.dump(x_scaler, scaler_path)

    feat_path = os.path.join(save_dir,
                            f"{datetime.now().strftime('%Y%m%d%H%M%S')}_features.json")
    with open(feat_path, "w") as f:
        json.dump(feat_cols, f, indent=2)

    logger.info(f"Saved model -> {model_path}")
    if scaler_path:
        logger.info(f"Saved scaler -> {scaler_path}")
    logger.info(f"Saved feature list -> {feat_path}")

    pred_tr = model.predict(Xtr)
    pred_va = model.predict(Xva)
    pred_te = model.predict(Xte)

    y_true_tr, y_pred_tr = _reconstruct_close(train, pred_tr)
    y_true_va, y_pred_va = _reconstruct_close(valid, pred_va)
    y_true_te, y_pred_te = _reconstruct_close(test,  pred_te)

    m_tr = _safe_metrics(y_true_tr, y_pred_tr)
    m_va = _safe_metrics(y_true_va, y_pred_va)
    m_te = _safe_metrics(y_true_te, y_pred_te)

    metrics_all = {"train": m_tr, "valid": m_va, "test": m_te}

    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(
        CFG.RESULTS_DIR,
        f"{datetime.now().strftime('%Y%m%d%H%M%S')}_metrics.json")
    save_metrics_json(json_path, metrics_all)
    logger.info(f"Saved metrics -> {json_path}")

    pred_df_test = pd.DataFrame({
        "actual": y_true_te,
        "predicted": y_pred_te,
    }).dropna()

    return {
        "best_params": best_params,
        "best_score": best_score,
        "metrics": metrics_all,
        "pred_test": pred_df_test,
        "metrics_json_path": json_path,
    }