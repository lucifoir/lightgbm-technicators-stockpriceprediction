import pandas as pd
import numpy as np

def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    close = df["Close"]
    delta = close.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(gain, index=close.index).ewm(alpha=1/period, adjust=False).mean()
    roll_down = pd.Series(loss, index=close.index).ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df

def add_roc(df: pd.DataFrame, period: int = 12) -> pd.DataFrame:
    df[f"roc_{period}"] = (df["Close"].pct_change(periods=period) * 100)
    return df

def add_stoch(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    ll = df["Close"].rolling(window=k_period, min_periods=k_period).min()
    hh = df["Close"].rolling(window=k_period, min_periods=k_period).max()
    rng = (hh - ll).replace(0, np.nan)
    k = (df["Close"] - ll) / rng * 100
    d = k.rolling(window=d_period, min_periods=d_period).mean()
    df[f"stoch_k_{k_period}_{d_period}"] = k
    df[f"stoch_d_{k_period}_{d_period}"] = d
    return df

def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    df["macd_line"] = macd_line
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_hist
    return df

def add_bbands(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    sma = df["Close"].rolling(window=period, min_periods=period).mean()
    std = df["Close"].rolling(window=period, min_periods=period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    df[f"bb_upper_{period}_{int(num_std)}"] = upper
    df[f"bb_lower_{period}_{int(num_std)}"] = lower
    df["bb_percent_b"] = (df["Close"] - lower) / (upper - lower)
    return df