
import os

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "earnings_1_week_ago",
    "earnings_2_weeks_ago",
    "trips_this_week",
    "trip_hours_this_week",
    "work_hours_this_week",
]

                                                                       
                                                                 
WEATHER_FEATURE_NAMES = [
    "temp_mean_c",
    "precip_mm",
    "snow_cm",
    "rainy_days",
]

WEATHER_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "weather_weekly.csv")

BOOTSTRAP_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "bootstrap_weeks.csv")


def load_bootstrap(limit=None):
    if not os.path.exists(BOOTSTRAP_CSV):
        return None
    b = pd.read_csv(BOOTSTRAP_CSV, parse_dates=["week_start", "week_end"])
    if limit is not None:
        b = b.head(limit)
    return b


def load_weather():
    if not os.path.exists(WEATHER_CSV):
        return None, None
    w = pd.read_csv(WEATHER_CSV, parse_dates=["week_start"])
    by_start = {
        r["week_start"].date():
            {c: float(r[c]) for c in WEATHER_FEATURE_NAMES}
        for _, r in w.iterrows()
    }
    means = {c: float(w[c].mean()) for c in WEATHER_FEATURE_NAMES}
    return by_start, means


def build_weekly_features(full: pd.DataFrame, daily: list,
                          use_weather: bool = False,
                          use_bootstrap: bool = False,
                          bootstrap_limit=None) -> pd.DataFrame:
    from datetime import datetime

    weather_by_start, weather_means = (
        load_weather() if use_weather else (None, None))

    rows = []
    for _, w in full.iterrows():
        ws, we = w["week_start"].date(), w["week_end"].date()
        dd = [d for d in daily
              if ws <= datetime.strptime(d["date"], "%Y-%m-%d").date() < we]
        row = {
            "week_start": w["week_start"],
            "earn": float(w["earnings_cad"]),
            "trips": int(w["trips"]),
            "trip_hours": sum(d["trip_hours"] for d in dd),
            "work_hours": sum(d["work_hours"] for d in dd),
            "days": len(dd),
        }
        if use_weather:
            if weather_by_start is None:
                raise FileNotFoundError(
                    f"weather file not found: {WEATHER_CSV}")
            vals = weather_by_start.get(ws, weather_means)
            row.update(vals)
        rows.append(row)
    if use_bootstrap:
        boot = load_bootstrap(limit=bootstrap_limit)
        if boot is None:
            raise FileNotFoundError(
                f"bootstrap file not found: {BOOTSTRAP_CSV}")
        for _, w in boot.iterrows():
            row = {
                "week_start": w["week_start"],
                "earn": float(w["earnings_cad"]),
                "trips": int(w["trips"]),
                "trip_hours": float(w["trip_hours"]),
                "work_hours": float(w["work_hours"]),
                "days": int(w["days_worked"]),
            }
            if use_weather:
                row.update({c: float(w[c]) for c in WEATHER_FEATURE_NAMES})
            rows.append(row)
    return pd.DataFrame(rows)


def _samples(features: pd.DataFrame, use_weather: bool = False):
    feats = features.to_dict("records")
    X, y = [], []
    for j in range(2, len(feats) - 1):
        row = [feats[j - 1]["earn"], feats[j - 2]["earn"],
               feats[j]["trips"], feats[j]["trip_hours"],
               feats[j]["work_hours"]]
        if use_weather:
            row += [feats[j][c] for c in WEATHER_FEATURE_NAMES]
        X.append(row)
        y.append(feats[j + 1]["earn"])
    return np.array(X, dtype=float), np.array(y, dtype=float)


def _make_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def _original_units(model, feature_names):
    scaler = model.named_steps["standardscaler"]
    ridge = model.named_steps["ridge"]
    coef = ridge.coef_ / scaler.scale_
    intercept = float(ridge.intercept_
                      - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))
    return dict(zip(feature_names, coef)), intercept


def _walk_forward_errors(make, X, y):
    errors = []
    for k in range(3, len(X)):
        m = make()
        m.fit(X[:k], y[:k])
        errors.append(abs(float(m.predict(X[k:k + 1])[0]) - y[k]))
    return errors


def _x_next(feats, use_weather: bool = False):
    last = feats[-1]
    row = [feats[-1]["earn"], feats[-2]["earn"],
           last["trips"], last["trip_hours"], last["work_hours"]]
    if use_weather:
        row += [last[c] for c in WEATHER_FEATURE_NAMES]
    return np.array([row], dtype=float)


def train_model(full: pd.DataFrame, daily: list,
                use_weather: bool = False,
                use_bootstrap: bool = False,
                bootstrap_limit=None) -> dict | None:
    features = build_weekly_features(
        full, daily, use_weather=use_weather,
        use_bootstrap=use_bootstrap, bootstrap_limit=bootstrap_limit)
    if len(features) < 6:
        return None
    X, y = _samples(features, use_weather=use_weather)
    if len(X) < 4:
        return None

    feature_names = FEATURE_NAMES + (
        WEATHER_FEATURE_NAMES if use_weather else [])
    model = _make_model()
    model.fit(X, y)
    train_mae = float(np.mean(np.abs(model.predict(X) - y)))
    errors = _walk_forward_errors(_make_model, X, y)
    walk_forward_mae = float(np.mean(errors)) if errors else None
    coefficients, intercept = _original_units(model, feature_names)
    return {
        "model": model,
        "feature_names": feature_names,
        "n_samples": len(X),
        "n_weeks": len(features),
        "train_mae": train_mae,
        "walk_forward_mae": walk_forward_mae,
        "next_prediction": max(0.0, float(model.predict(_x_next(features.to_dict("records"), use_weather=use_weather))[0])),
        "coefficients": coefficients,
        "intercept": intercept,
        "use_weather": use_weather,
        "use_bootstrap": use_bootstrap,
    }


def _make_mlp():
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(16,), activation="relu",
                         alpha=1.0, max_iter=2000, random_state=42)),
        transformer=StandardScaler())


def train_mlp_model(full: pd.DataFrame, daily: list,
                    use_weather: bool = False,
                    use_bootstrap: bool = False,
                    bootstrap_limit=None) -> dict | None:
    features = build_weekly_features(
        full, daily, use_weather=use_weather,
        use_bootstrap=use_bootstrap, bootstrap_limit=bootstrap_limit)
    if len(features) < 6:
        return None
    X, y = _samples(features, use_weather=use_weather)
    if len(X) < 4:
        return None

    feature_names = FEATURE_NAMES + (
        WEATHER_FEATURE_NAMES if use_weather else [])
    model = _make_mlp()
    model.fit(X, y)
    train_mae = float(np.mean(np.abs(model.predict(X) - y)))
    errors = _walk_forward_errors(_make_mlp, X, y)
    walk_forward_mae = float(np.mean(errors)) if errors else None
    return {
        "model": model,
        "feature_names": feature_names,
        "n_samples": len(X),
        "n_weeks": len(features),
        "train_mae": train_mae,
        "walk_forward_mae": walk_forward_mae,
        "next_prediction": max(0.0, float(model.predict(_x_next(features.to_dict("records"), use_weather=use_weather))[0])),
        "coefficients": None,
        "intercept": None,
        "architecture": "MLP (16,) ReLU, alpha=1.0, target standardized",
        "use_weather": use_weather,
        "use_bootstrap": use_bootstrap,
    }
