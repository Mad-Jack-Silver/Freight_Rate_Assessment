# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
## The solution

### Setup & run

```bash
python -m pip install -r requirements.txt
python main.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`main.py` does everything: trains the model, prints holdout metrics, saves
`model.joblib` + `metrics.json`, writes `validation_predictions.csv`, and
fills `predicted_rate` in `data/december_chart_inputs.csv` in place. It's
idempotent — re-running it retrains and re-predicts from scratch.

### Project layout

```
data/                          input data (see below)
src/features.py                shared feature engineering (train + predict use the same code)
src/train.py                   chronological split, model comparison, saves model.joblib
src/predict.py                 loads model.joblib, writes both prediction outputs
main.py                        runs train.py then predict.py
model.joblib                   trained model (created by main.py)
metrics.json                   holdout metrics (created by main.py)
validation_predictions.csv     final deliverable (created by main.py)
```

### Data quality issues found and how they were handled

- **`weight` has negative values** in both train and validation (a sign-flip
  error, not a different kind of missing data) — fixed with `abs()`.
- **`weight` and `market_index` have real missing values** — left as `NaN`.
  `HistGradientBoostingRegressor` routes missing values to whichever branch
  minimizes loss during training, so no artificial mean/median imputation
  was needed for the main model (a linear baseline model, used only for
  comparison, does median-impute since it can't handle `NaN` at all).
- **Date formats differ across files**: `train_test.csv` and
  `december_chart_inputs.csv` use `YYYY-MM-DD`; `validation.csv` uses
  `DD/MM/YYYY` (confirmed by checking that the second slash-separated
  component is always 11 or 12). Every date is parsed with an explicit,
  source-specific format — never auto-inferred — since guessing wrong
  silently corrupts rows instead of raising an error.
- **8 cities in `validation.csv` never appear in `train_test.csv`**
  (Jackson, Norfolk, Charlotte, Knoxville, Laredo, San Diego, Allentown,
  Chicago). City name is therefore not used as a categorical feature at
  all — pickup/delivery lat/lon are used instead, which generalize to any
  coordinate whether or not that city name was seen during training.
- **`december_chart_inputs.csv` doesn't include lat/lon, `market_index`, or
  `quote_signal` columns at all.** Coordinates are looked up from
  `data/city_coords.csv` (built from every city seen in train + validation);
  the two missing numeric columns are filled with `NaN`, same as any other
  missing value.

### Validation approach

Chronological (time-based) split of `train_test.csv`: train on Jan 1 – Aug
31 2025 (~80%), hold out Sep 1 – Oct 31 2025 (~20%) for metrics. A random
split was deliberately avoided — the real task is forecasting forward into
Nov/Dec 2025, which the model has never seen, and a random split would leak
"future" rows into training and overstate expected accuracy. Once the
holdout confirmed the model choice, the final model was refit on all of
`train_test.csv` before generating the actual predictions.

### Model

`HistGradientBoostingRegressor` (scikit-learn), chosen over a `Ridge`
linear baseline and a mean-only baseline:

| model | holdout MAE | holdout MAPE |
|---|---|---|
| mean baseline | $1,178.80 | 83.4% |
| Ridge (linear) | $157.69 | 8.7% |
| HistGradientBoosting | $134.24 | 6.3% |

By far the strongest single predictor is `distance` (permutation importance
≈0.90); `haversine_distance` and `equipment` contribute a smaller amount.
`market_index`, `quote_signal`, weight, and the date-derived features
contribute very little in this dataset.

### Known limitation

`train_test.csv` only covers Jan–Oct 2025, so Nov/Dec (both
`validation.csv` and `december_chart_inputs.csv`) are technically outside
the training date range. Seasonality is encoded cyclically (sin/cos of
day-of-year) so December sits numerically close to January rather than
being a completely novel value, but this is a genuine extrapolation, not
a learned Nov/Dec pattern — there is no historical data for the model to
learn a holiday-season effect from, so the December chart is intentionally
close to flat rather than showing a speculative swing.
