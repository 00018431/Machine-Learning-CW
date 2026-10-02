# Mortgage Approval Prediction (HMDA NY 2025)

Binary classification: predict approval vs denial of home-purchase mortgage applications
in New York State, 2025, using public HMDA data.

## Data
- Source: FFIEC HMDA Data Browser (public data, U.S. federal government)
- Filters: state = NY, year = 2025, loan purpose = home purchase, action taken = approved (1) or denied (3)
- Download:
```
uv run python src/download_data.py
```

## Setup
With uv (exact locked versions):
```
uv sync
```
Or with pip:
```
pip install -r requirements.txt
```

## Run
- Notebooks: `uv run jupyter notebook`
- App: `uv run streamlit run app/Home.py`

## Project structure
```
app/              Streamlit multi-page app
data/raw/         downloaded dataset (not committed; run the download script)
data/processed/   cleaned sample used by the app
notebooks/        analysis notebooks (EDA, preparation, modelling, evaluation)
src/              reusable scripts
models/           saved final model
```

## Live app
TBA

## License
MIT