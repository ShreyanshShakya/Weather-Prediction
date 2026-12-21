# Weather forecasting benchmark

This benchmark measures next-calendar-day average-temperature prediction against two simple baselines.

Methods:
- Persistence: tomorrow's temperature equals today's observed average temperature.
- Seasonal naive: tomorrow's temperature equals the observed temperature on the same calendar date one year earlier.
- City-specific XGBoost: trained on the chronological training portion of each city's time series.

## Run on Kaggle

Attach the original dataset to a Kaggle notebook. Then run:

    python benchmarks/run_benchmarks.py --data-root /kaggle/input/indian-5000-cities-weather-data --output-dir /kaggle/working/weather-benchmark --max-cities 25

Start with 25 cities as a pilot. Verify the actual Kaggle mount path first; pass that path if it differs. Run a single city with:

    python benchmarks/run_benchmarks.py --data-root /kaggle/input/indian-5000-cities-weather-data --output-dir /kaggle/working/weather-benchmark-jaipur --cities jaipur

## Outputs

- per_city_results.csv: per-city metrics for each method.
- model_summary.csv: aggregate median/mean errors and timing.
- run_metadata.json: data discovery, split definition, completed cities and failures.

## Methodology and limitations

The original training notebook computes its MAE against the temperature in the same processed row. That score does not, by itself, establish next-day forecasting performance. This harness explicitly shifts the label to the next calendar day, uses chronological evaluation, and rejects date gaps when constructing next-day labels.

The three methods are scored on identical test dates for which the one-year seasonal baseline exists. Cities without enough historical coverage are skipped. The initial XGBoost configuration is fixed rather than tuned. The benchmark does not upload models or alter production artifacts.

Before interpreting results, verify that numeric weather fields in each CSV are genuinely available at forecast issuance time. Current-day observed weather is allowed only if the forecast is generated after those observations are available. Do not compare these results directly with the old same-row MAE.
