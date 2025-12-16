import pandas as pd
from config.settings import CFG

def time_split(df: pd.DataFrame):
    n = len(df)
    n_train = int(n * CFG.TRAIN_FRAC)
    n_valid = int(n * CFG.VALID_FRAC)
    
    train = df.iloc[:n_train]
    valid = df.iloc[n_train:n_train + n_valid]
    test  = df.iloc[n_train + n_valid:]
    
    return train, valid, test
