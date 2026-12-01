"""Train the pre-trip XGBoost model used by the Streamlit app (app.py).

Same cleaning, features, split and hyperparameters as the team's XGBoost notebook
(notebooks/boosting/XGBoost_Pre_trip_SHAP.ipynb), so the numbers match the slides
(test MAE $4.2898, RMSE $7.6429, R2 0.796).

    python train_model.py              # whole month, about 10 to 20 minutes
    python train_model.py --sample 300000   # quick check that it runs

Writes models/xgb_pretrip.json, models/categories.json and models/metrics.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = "data/yellow_tripdata_2026-05.parquet"
OUT = Path("models")
FEATURES = ["PULocationID", "DOLocationID", "pickup_hour", "pickup_dayofweek", "is_weekend"]

# Best settings from the notebook's 10-trial search (validation MAE $4.2265).
PARAMS = dict(subsample=1.0, reg_lambda=1, min_child_weight=10, max_depth=6,
              learning_rate=0.03, gamma=1, colsample_bytree=0.9)


def load_clean(path):
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID",
            "DOLocationID", "trip_distance", "fare_amount"]
    df = pd.read_parquet(path, columns=cols)
    minutes = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    ok = (
        df["fare_amount"].between(0.01, 500)
        & df["trip_distance"].between(0.01, 150)
        & minutes.between(1, 240)
        & df["PULocationID"].between(1, 265)
        & df["DOLocationID"].between(1, 265)
        & (df["tpep_pickup_datetime"] >= "2026-05-01")
        & (df["tpep_pickup_datetime"] < "2026-06-01")
    )
    df = df.loc[ok].sort_values("tpep_pickup_datetime").reset_index(drop=True)
    hour = df["tpep_pickup_datetime"].dt.hour
    dow = df["tpep_pickup_datetime"].dt.dayofweek
    X = pd.DataFrame({
        "PULocationID": df["PULocationID"].astype("int16").astype("category"),
        "DOLocationID": df["DOLocationID"].astype("int16").astype("category"),
        "pickup_hour": hour.astype("int8"),
        "pickup_dayofweek": dow.astype("int8"),
        "is_weekend": (dow >= 5).astype("int8"),
    })[FEATURES]
    return X, df["fare_amount"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--sample", type=int, default=0, help="use only the first N trips (0 = all)")
    ap.add_argument("--trees", type=int, default=1000)
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"Cannot find {args.data}. Put the May 2026 parquet file in the data/ folder.")

    X, y = load_clean(args.data)
    if args.sample:
        X, y = X.iloc[:args.sample], y.iloc[:args.sample]
    n = len(X)
    a, b = int(n * 0.70), int(n * 0.85)  # chronological 70/15/15
    X_tr, X_va, X_te = X.iloc[:a], X.iloc[a:b], X.iloc[b:]
    y_tr, y_va, y_te = y.iloc[:a], y.iloc[a:b], y.iloc[b:]
    print(f"{n:,} trips | train {len(X_tr):,} | validation {len(X_va):,} | test {len(X_te):,}")

    model = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=args.trees, tree_method="hist",
        enable_categorical=True, eval_metric="mae", early_stopping_rounds=50,
        random_state=42, n_jobs=-1, **PARAMS)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    print(f"Trained in {time.perf_counter() - t0:.0f}s ({model.best_iteration + 1} trees)")

    pred = model.predict(X_te)
    metrics = {
        "test_mae": float(mean_absolute_error(y_te, pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "test_r2": float(r2_score(y_te, pred)),
        "trips_total": int(n), "trips_train": int(len(X_tr)), "trips_test": int(len(X_te)),
        "trees": int(model.best_iteration + 1),
        "avg_fare_train": float(y_tr.mean()),
        "quick_sample": bool(args.sample),
    }
    print(f"Test MAE ${metrics['test_mae']:.2f} | RMSE ${metrics['test_rmse']:.2f} | R2 {metrics['test_r2']:.3f}")

    OUT.mkdir(exist_ok=True)
    model.save_model(OUT / "xgb_pretrip.json")
    # The zone IDs the model saw in training (the app only offers these)
    cats = {c: [int(z) for z in X_tr[c].cat.categories] for c in ["PULocationID", "DOLocationID"]}
    (OUT / "categories.json").write_text(json.dumps(cats))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {OUT / 'xgb_pretrip.json'}")


if __name__ == "__main__":
    main()
