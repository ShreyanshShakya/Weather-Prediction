# Daily-average weather forecasting benchmark

The source city CSVs contain hourly timestamps. This harness first aggregates numeric weather observations to UTC calendar-day means, retaining only days with at least 18 distinct hourly observations by default.

It predicts the next UTC calendar day's mean temperature_2m using:
- persistence: current UTC day's mean temperature;
- seasonal naive: mean temperature on the same calendar date one year earlier;
- city-specific XGBoost using current-day daily weather aggregates, lagged temperature, rolling temperature, and known target-day calendar features.

## Kaggle run

    python benchmarks/run_benchmarks.py --data-root /kaggle/input/datasets/mukeshdevrath007/indian-5000-cities-weather-data --output-dir /kaggle/working/weather-benchmark-daily --max-cities 25

The current-day aggregate predictors assume the forecast is issued **after the current UTC day has completed**. If the product must forecast earlier, current-day full-day aggregates are unavailable and the feature/forecast-origin design must change.

Outputs: per_city_results.csv, model_summary.csv, and run_metadata.json.

Do not compare results from the earlier hourly-row/deduplicate benchmark with this daily-mean benchmark; they measure different targets.
