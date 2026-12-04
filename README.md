# Mortgage Denial Prediction — HMDA New York 2025

Retrospective analysis of home-purchase mortgage applications in New York State, 2025: predict whether an
application was **denied (1)** or **approved (0)** using only information available before the lender's decision,
explain which factors are associated with denial, and audit whether the model's errors differ across
protected groups.

> Academic coursework (WIUT 6COSC017C-n, Machine Learning and Data Analytics). Not a lending decision system.
> Results are statistical associations, not causal effects.

## Live app

https://hmda-ny-mortgage-denial-18431.streamlit.app

## Data

- **Source:** FFIEC HMDA public Loan/Application Register, via the HMDA Data Browser API (U.S. federal public data)
- **Filters:** state = NY, year = 2025, loan purpose = home purchase (1), action taken = originated (1) or denied (3)
- **Size:** 138,106 applications × 99 columns; 13.2% denied
- **URL:** https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=NY&years=2025&actions_taken=1,3&loan_purposes=1

The raw file is not committed. Download it with:
```
uv run python src/download_data.py
```
Do not open the CSV in Excel: it converts `total_units` values such as "5-24" into dates.

## Setup

Requires Python 3.13.

With [uv](https://docs.astral.sh/uv/) (exact locked versions from `uv.lock`):
```
uv sync
```
Or with pip:
```
pip install -r requirements.txt
```
`requirements.txt` is generated from `uv.lock` (`uv export --no-hashes --format requirements-txt -o requirements.txt`).

## Run

1. Download the data (see above).
2. Run the notebooks in order:
   ```
   uv run jupyter notebook
   ```
   - `notebooks/eda.ipynb` — exploratory data analysis, leakage audit, cleaning decisions
   - `notebooks/modelling.ipynb` — split, preprocessing, model training and tuning, sensitivity test,
     threshold, test evaluation, permutation importance, fairness audit. Saves the files in `models/`,
     `data/processed/` and `reports/figures/`.
3. Start the app:
   ```
   uv run streamlit run app/Home.py
   ```
   The app reads the saved model and data files, so it runs without the raw data.

## Method

| Step | Choice |
|---|---|
| Leakage | Post-decision fields removed (pricing, denial reasons, purchaser type, HOEPA status, `initially_payable_to_institution`) |
| Protected attributes | Race, ethnicity, sex and age never used as inputs; used only for the fairness audit |
| Split | Stratified 70 / 15 / 15 (train / validation / test), seed 42, before any fitting |
| Preprocessing | scikit-learn Pipelines fitted on training data only: imputation, log transform and scaling (linear model), one-hot encoding |
| Models | Dummy baseline, Logistic Regression, Random Forest, HistGradientBoosting |
| Tuning | Stratified 3-fold cross-validation on the training set, scored by PR-AUC |
| Main metric | PR-AUC (average precision); also recall, precision, specificity, F1, ROC-AUC |
| Threshold | Chosen on validation for a target recall of 0.70 |
| Sensitivity test | Final model with vs without borderline features (`aus-1`, `applicant_credit_score_type`, missing-value flags) |

## Results (test set, used once)

| Model | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Dummy (baseline) | 0.132 | 0.500 | 1.000 | 0.132 |
| Logistic Regression | 0.502 | 0.809 | 0.705 | 0.303 |
| Random Forest | 0.682 | 0.869 | 0.710 | 0.425 |
| **HistGradientBoosting (final)** | **0.686** | **0.873** | **0.716** | **0.437** |
| HistGradientBoosting without borderline features | 0.655 | 0.858 | 0.716 | 0.380 |

Full results, figures and the fairness audit are in `notebooks/modelling.ipynb` and the app.

## Project structure

```
app/              Streamlit multi-page app (Home.py + 5 pages)
data/raw/         downloaded dataset (not committed)
data/processed/   app sample, test predictions, permutation importance
docs/             decision log and coordination evidence
models/           saved final model (HGB), Logistic Regression, metadata
notebooks/        eda.ipynb, modelling.ipynb
reports/figures/  figures used in the report
src/              cleaning, preprocessing pipeline, model definitions, data download
```

## License

MIT — see `LICENSE`.
