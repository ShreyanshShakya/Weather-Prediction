# Daily-average weather forecasting: feature ablation

Source files contain hourly weather observations. The benchmark aggregates to UTC daily values, requiring at least 18 distinct hourly observations per day. Precipitation, rain, and snowfall are summed; other numeric weather fields are averaged.

Target: next UTC calendar day's mean temperature.

## Models compared

- persistence: current-day mean temperature, untrained baseline;
- seasonal_naive_1y: mean temperature on the same calendar date one year earlier;
- temperature_history_xgb: current-day mean temperature, 1- and 2-day lags, 7-day rolling mean and standard deviation;
- weather_only_xgb: daily weather fields excluding target temperature, with no temperature-history or calendar predictors;
- calendar_only_xgb: known target-day calendar features only;
- full_features_xgb: temperature history + weather + calendar.

Each XGBoost variant uses the same fixed configuration, chronological split, and common test dates within each city. This is a controlled feature-group ablation, not hyperparameter optimization.

## Kaggle run

    python benchmarks/run_benchmarks.py --data-root /kaggle/input/datasets/mukeshdevrath007/indian-5000-cities-weather-data --output-dir /kaggle/working/weather-feature-ablation --max-cities 25 --min-hours-per-day 18

Forecast-origin assumption: the forecast is issued after the current UTC day has completed, so current-day daily aggregates are available. If the deployed product forecasts earlier, redesign predictors using only information available at that time.

Outputs:
- per_city_results.csv: per-city metrics and MAE improvement versus persistence;
- model_summary.csv: aggregate metrics and city win counts;
- run_metadata.json: split, coverage threshold, feature groups, and run scope.

Do not compare these results directly with the earlier hourly-row benchmark.
