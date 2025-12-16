import json
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def compute_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": float(rmse), "MAE": float(mae), "R2": float(r2)}


def save_metrics_json(path: str, metrics: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

def print_metrics_table(metrics_data: dict):
    print("\n📊 Model Performance Metrics")
    print(f"{'Set':<10}{'RMSE':>10}{'MAE':>10}{'R2':>10}")
    print("-" * 40)

    for dataset_name, metrics in metrics_data.items():
        
        set_label = dataset_name.capitalize()
        
        rmse = metrics.get('RMSE', float('nan'))
        mae = metrics.get('MAE', float('nan'))
        r2 = metrics.get('R2', float('nan'))
        
        print(f"{set_label:<10}{rmse:>10.4f}{mae:>10.4f}{r2:>10.4f}")