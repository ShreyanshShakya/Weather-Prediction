#!/usr/bin/env python3
"""Daily-average next-day temperature benchmark with controlled feature ablations."""
from __future__ import annotations
import argparse, json, logging, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

LOG = logging.getLogger("weather_benchmark")
DATE_COLS = ("date", "datetime", "time")
TEMP_COLS = ("temperature_2m", "tavg", "avg_temp", "average_temperature")
TEMP_HISTORY = ["temperature_today_daily_mean", "temperature_lag_1d",
                "temperature_lag_2d", "temperature_mean_7d", "temperature_std_7d"]
CALENDAR = ["target_month", "target_day_of_year", "target_day_of_week",
            "target_year", "target_doy_sin", "target_doy_cos"]

def city_id(path: Path) -> str:
    value = re.sub(r"[_-](daily|weather|data).*$", "", path.stem.lower())
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_") or path.parent.name.lower()

def load_city(paths: list[Path], min_hours: int) -> pd.DataFrame:
    """Aggregate hourly observations to UTC daily values."""
    parts = []
    for path in paths:
        frame = pd.read_csv(path, low_memory=False)
        dc = next((c for c in DATE_COLS if c in frame.columns), None)
        tc = next((c for c in TEMP_COLS if c in frame.columns), None)
        if dc is None or tc is None:
            LOG.warning("Skipping %s: no recognized date/temperature column", path)
            continue
        frame = frame.copy()
        frame["__timestamp"] = pd.to_datetime(frame[dc], errors="coerce", utc=True)
        frame = frame.dropna(subset=["__timestamp"])
        if frame.empty:
            continue
        frame["__date"] = frame["__timestamp"].dt.floor("D")
        frame["__temp"] = pd.to_numeric(frame[tc], errors="coerce")
        numeric_cols = [c for c in frame.select_dtypes(include=[np.number]).columns
                        if c != "__temp" and c != tc
                        and not str(c).lower().startswith("unnamed")
                        and str(c).lower() not in {"index", "level_0"}]
        agg_spec = {"__temp": ("__temp", "mean"), "__hours": ("__timestamp", "nunique")}
        for col in numeric_cols:
            low = str(col).lower()
            operation = "sum" if any(token in low for token in ("precipitation", "rain", "snowfall")) else "mean"
            agg_spec["feature_" + str(col)] = (col, operation)
        agg = frame.groupby("__date").agg(**agg_spec).reset_index()
        agg = agg[agg["__hours"] >= min_hours]
        parts.append(agg)
    if not parts:
        return pd.DataFrame()
    daily = pd.concat(parts, ignore_index=True, sort=False)
    return daily.sort_values("__date").drop_duplicates("__date", keep="last").reset_index(drop=True)

def supervised(data: pd.DataFrame):
    d = data.sort_values("__date").reset_index(drop=True)
    dates = pd.to_datetime(d["__date"])
    temp = pd.to_numeric(d["__temp"], errors="coerce")
    weather_cols = [c for c in d.columns if c.startswith("feature_")]
    X = d[weather_cols].copy()
    X["temperature_today_daily_mean"] = temp
    X["temperature_lag_1d"] = temp.shift(1)
    X["temperature_lag_2d"] = temp.shift(2)
    X["temperature_mean_7d"] = temp.rolling(7, min_periods=7).mean()
    X["temperature_std_7d"] = temp.rolling(7, min_periods=7).std()
    target_date = dates.shift(-1)
    X["target_month"] = target_date.dt.month
    X["target_day_of_year"] = target_date.dt.dayofyear
    X["target_day_of_week"] = target_date.dt.dayofweek
    X["target_year"] = target_date.dt.year
    X["target_doy_sin"] = np.sin(2 * np.pi * X["target_day_of_year"] / 365.25)
    X["target_doy_cos"] = np.cos(2 * np.pi * X["target_day_of_year"] / 365.25)
    y = temp.shift(-1)
    consecutive = (target_date - dates).dt.days.eq(1)
    # Weather predictors may be missing or entirely unavailable for a city.
    # Keep rows based only on the target and required temperature/calendar history.
    required_features = TEMP_HISTORY + CALENDAR
    valid = consecutive & y.notna() & X[required_features].notna().all(axis=1)
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    target_date = target_date.loc[valid].reset_index(drop=True)
    current_temp = temp.loc[valid].reset_index(drop=True)
    weather_features = [c for c in weather_cols if c not in {"feature_temperature_2m"}]
    # Target temperature is represented only by the explicit temperature-history group.
    return X, y, target_date, current_temp, weather_features

def metrics(actual, predicted):
    return {"mae_c": float(mean_absolute_error(actual, predicted)),
            "rmse_c": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan")}

def fit_ablation(city, model_name, feature_names, Xtr, Xte, ytr, actual, common, split):
    if not feature_names:
        return None
    model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
        random_state=42, n_jobs=-1, verbosity=0)
    t0 = time.perf_counter()
    model.fit(Xtr[feature_names], ytr)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    prediction = model.predict(Xte[feature_names])
    predict_s = time.perf_counter() - t0
    return {"city": city, "model": model_name, **metrics(actual, prediction[common]),
            "n_features": len(feature_names), "n_train": split,
            "n_test_common": int(common.sum()), "train_seconds": train_s,
            "predict_ms_per_row": 1000 * predict_s / max(len(Xte), 1)}

def evaluate(city, data, test_fraction):
    X, y, target_dates, current_temp, weather_features = supervised(data)
    if len(X) < 120:
        LOG.warning("%s: only %d valid daily rows; skipped", city, len(X))
        return []
    split = int(len(X) * (1 - test_fraction))
    if split < 60 or len(X) - split < 20:
        LOG.warning("%s: insufficient train/test rows", city)
        return []
    Xtr, Xte = X.iloc[:split].copy(), X.iloc[split:].copy()
    ytr, yte = y.iloc[:split], y.iloc[split:]

    # Fit preprocessing on training data only. Drop city-specific weather columns
    # that have no observations in the training period; median-impute the rest.
    requested_weather_features = list(weather_features)
    weather_features = [c for c in requested_weather_features if Xtr[c].notna().any()]
    dropped_weather_features = [c for c in requested_weather_features if c not in weather_features]
    if weather_features:
        weather_medians = Xtr[weather_features].median()
        Xtr.loc[:, weather_features] = Xtr[weather_features].fillna(weather_medians)
        Xte.loc[:, weather_features] = Xte[weather_features].fillna(weather_medians)
    weather_imputed_train = int(X.iloc[:split][weather_features].isna().sum().sum()) if weather_features else 0
    weather_imputed_test = int(X.iloc[split:][weather_features].isna().sum().sum()) if weather_features else 0
    dates = pd.to_datetime(target_dates.iloc[split:])
    lookup = pd.Series(data["__temp"].to_numpy(), index=pd.to_datetime(data["__date"]).dt.normalize())
    seasonal = (dates - pd.DateOffset(years=1)).map(lookup)
    common = seasonal.notna().to_numpy()
    if common.sum() < 10:
        LOG.warning("%s: insufficient one-year history; skipped", city)
        return []
    actual = yte.to_numpy()[common]
    persistence = current_temp.iloc[split:].to_numpy()[common]
    rows = []
    preprocessing_audit = {
        "n_weather_features_requested": len(requested_weather_features),
        "n_weather_features_used": len(weather_features),
        "dropped_all_missing_weather_features": "|".join(dropped_weather_features),
        "weather_missing_values_imputed_train": weather_imputed_train,
        "weather_missing_values_imputed_test": weather_imputed_test,
    }
    for name, pred in (("persistence", persistence), ("seasonal_naive_1y", seasonal.to_numpy()[common])):
        rows.append({"city": city, "model": name, **metrics(actual, pred),
                     "n_features": 0, "n_train": split, "n_test_common": int(common.sum()),
                     "train_seconds": 0.0, "predict_ms_per_row": 0.0,
                     **preprocessing_audit})
    weather = weather_features
    temp_history = TEMP_HISTORY
    calendar = CALENDAR
    variants = [
        ("temperature_history_xgb", temp_history),
        ("weather_only_xgb", weather),
        ("calendar_only_xgb", calendar),
        ("full_features_xgb", temp_history + weather + calendar),
    ]
    for name, features in variants:
        row = fit_ablation(city, name, features, Xtr, Xte, ytr, actual, common, split)
        if row is not None:
            row.update(preprocessing_audit)
            rows.append(row)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    p.add_argument("--max-cities", type=int, default=0)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--min-hours-per-day", type=int, default=18)
    p.add_argument("--cities", nargs="*", default=None)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 0.05 <= args.test_fraction <= 0.4:
        p.error("--test-fraction must be between 0.05 and 0.4")
    if not 1 <= args.min_hours_per_day <= 24:
        p.error("--min-hours-per-day must be between 1 and 24")
    files = sorted(args.data_root.rglob("*.csv"))
    if not files:
        raise FileNotFoundError("No CSV files found beneath " + str(args.data_root))
    groups = {}
    for f in files:
        groups.setdefault(city_id(f), []).append(f)
    selected = sorted(groups)
    if args.cities:
        selected = [c for c in selected if c in {x.lower() for x in args.cities}]
    if args.max_cities:
        selected = selected[:args.max_cities]
    if not selected:
        raise RuntimeError("No cities selected; check data-root and city IDs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    LOG.info("Found %d CSV files / %d city groups; running %d", len(files), len(groups), len(selected))
    for i, city in enumerate(selected, 1):
        LOG.info("[%d/%d] %s", i, len(selected), city)
        try:
            data = load_city(groups[city], args.min_hours_per_day)
            if data.empty:
                LOG.warning("%s: no daily records after coverage filtering", city)
                continue
            results.extend(evaluate(city, data, args.test_fraction))
        except Exception as exc:
            LOG.exception("%s failed", city)
            failures.append({"city": city, "error": repr(exc)})
    raw = pd.DataFrame(results)
    raw.to_csv(args.output_dir / "per_city_results.csv", index=False)
    if not raw.empty:
        summary = raw.groupby("model").agg(
            cities=("city", "nunique"), median_mae_c=("mae_c", "median"),
            mean_mae_c=("mae_c", "mean"), median_rmse_c=("rmse_c", "median"),
            median_r2=("r2", "median"), total_test_rows=("n_test_common", "sum"),
            median_train_seconds=("train_seconds", "median"),
            median_predict_ms_per_row=("predict_ms_per_row", "median")).reset_index()
        baseline = raw[raw["model"] == "persistence"][["city", "mae_c"]].rename(columns={"mae_c": "persistence_mae_c"})
        raw = raw.merge(baseline, on="city", how="left")
        raw["mae_improvement_vs_persistence_pct"] = (
            (raw["persistence_mae_c"] - raw["mae_c"]) / raw["persistence_mae_c"] * 100
        )
        raw.to_csv(args.output_dir / "per_city_results.csv", index=False)
        wins = raw[raw["model"] != "persistence"].groupby("model").apply(
            lambda g: int((g["mae_c"] < g["persistence_mae_c"]).sum()), include_groups=False
        ).rename("cities_beating_persistence").reset_index()
        summary = summary.merge(wins, on="model", how="left")
        summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    else:
        summary = pd.DataFrame()
    report = {"data_root": str(args.data_root), "csv_files": len(files),
        "city_groups": len(groups), "selected_cities": selected,
        "completed_cities": sorted(raw["city"].unique().tolist()) if not raw.empty else [],
        "failures": failures, "test_fraction": args.test_fraction,
        "min_hours_per_day": args.min_hours_per_day,
        "aggregation": "UTC daily means; precipitation/rain/snowfall summed; other numeric weather variables averaged",
        "target": "next UTC calendar day's mean temperature",
        "forecast_origin": "after current UTC day completion; current-day daily aggregates are predictors",
        "ablation": {"temperature_history_xgb": TEMP_HISTORY,
                     "weather_only_xgb": weather_features if 'weather_features' in locals() else "per-city weather fields",
                     "calendar_only_xgb": CALENDAR,
                     "full_features_xgb": "temperature history + weather + calendar"},
        "split": "chronological; last test_fraction of valid daily supervised rows",
        "comparison": "same city-specific chronological split and common test dates across all methods",
        "missing_weather_policy": {
            "row_validity": "weather predictor missingness does not remove target rows; target, temperature-history, and calendar fields must be valid",
            "all_missing_columns": "drop weather columns with no non-null values in the training partition, separately per city",
            "partial_missing_values": "median-impute using training-partition medians only; apply unchanged medians to test",
            "zero_imputation": "not used",
            "audit_fields": ["n_weather_features_requested", "n_weather_features_used",
                            "dropped_all_missing_weather_features",
                            "weather_missing_values_imputed_train", "weather_missing_values_imputed_test"]
        },
        "artifacts": ["per_city_results.csv", "model_summary.csv"]}
    (args.output_dir / "run_metadata.json").write_text(json.dumps(report, indent=2))
    LOG.info("Done: %d/%d cities completed; %d failures", len(report["completed_cities"]), len(selected), len(failures))

if __name__ == "__main__":
    main()
