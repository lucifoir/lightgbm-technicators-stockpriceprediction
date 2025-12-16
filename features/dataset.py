import os
import warnings
import pandas as pd
from config.settings import CFG
from .indicators import add_rsi, add_roc, add_stoch, add_macd, add_bbands

warnings.filterwarnings("ignore", category=FutureWarning)

def load_yfinance_close_only(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, progress=False)
    
    if isinstance(df, pd.DataFrame):
        if "Close" not in df.columns:
            raise ValueError("Column 'Close' not found from yfinance download.")
        df = df[["Close"]].dropna().sort_index()
    else:
        raise ValueError("Unexpected data format from yfinance.")
    
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(-1, axis=1)
    
    return df


def make_base_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for k in (1, 3, 7):
        out[f"lag_{k}"] = out["Close"].shift(k)
    return out


def apply_indicators(
    df: pd.DataFrame,
    use_rsi: bool,
    use_roc: bool,
    use_stoch: bool,
    use_macd: bool,
    use_bb: bool,
) -> pd.DataFrame:
    out = df.copy()
    if use_rsi:   out = add_rsi(out)
    if use_roc:   out = add_roc(out)
    if use_stoch: out = add_stoch(out)
    if use_macd:  out = add_macd(out)
    if use_bb:    out = add_bbands(out)
    return out


def build_dataset(scenario: str, single_it: str | None) -> pd.DataFrame:
    df = load_yfinance_close_only(CFG.TICKER, CFG.DATE_START, CFG.DATE_END)
    df = make_base_features(df)

    if scenario == "basic" or scenario == "tuned":
        pass
    elif scenario == "single_it":
        flags = dict(rsi=False, roc=False, stoch=False, macd=False, bb=False)
        if single_it not in flags:
            raise ValueError("single_it must be one of: rsi|roc|stoch|macd|bb")
        flags[single_it] = True
        df = apply_indicators(df, **{
            "use_rsi": flags["rsi"],
            "use_roc": flags["roc"],
            "use_stoch": flags["stoch"],
            "use_macd": flags["macd"],
            "use_bb": flags["bb"],
        })
    elif scenario == "combo_it":
        df = apply_indicators(df, True, True, True, True, True)
    else:
        raise ValueError("Unknown scenario")

    df["y_next"] = df["Close"].shift(-1)
    df["y_diff"] = df["y_next"] - df["Close"]

    df = df.dropna().copy()

    # if CFG.SCALE_NUMERIC:
    #     from sklearn.preprocessing import StandardScaler
    #     feature_cols = [c for c in df.columns if c not in ["Close", "y_diff"]]
    #     scaler = StandardScaler()
    #     df[feature_cols] = scaler.fit_transform(df[feature_cols])

    df.columns = (
        df.columns
        .str.replace(r'[^0-9a-zA-Z_]+', '_', regex=True)
        .str.strip('_')
    )
    
    return df


def feature_columns(scenario: str, single_it: str | None) -> list[str]:
    cols = list(CFG.BASELINE_FEATURES)

    IND_COLS = {
        "rsi": ["rsi_14"],
        "roc": ["roc_12"],
        "stoch": ["stoch_k_14_3", "stoch_d_14_3"],
        "macd": ["macd_line", "macd_signal", "macd_hist"],
        "bb": ["bb_upper_20_2", "bb_lower_20_2", "bb_percent_b"],
    }

    if scenario == "single_it":
        if single_it not in IND_COLS:
            raise ValueError("single_it must be one of: rsi|roc|stoch|macd|bb")
        cols += IND_COLS[single_it]
    elif scenario == "combo_it":
        for v in IND_COLS.values():
            cols += v

    return cols