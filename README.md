# Mortgage Approval Prediction (HMDA NY 2025)

Binary classification: predict approval vs denial of home-purchase mortgage applications.

## Data
Source: FFIEC HMDA Data Browser (public). Filters: NY, 2025, home purchase, actions 1 & 3.
Download: `uv run python src/download_data.py`

## Setup
```
uv sync
```
or, with plain pip:
```
pip install -r requirements.txt
```

## Run
- Notebooks: `uv run jupyter notebook`
- App: `uv run streamlit run app/Home.py`

## Live app
_TBA_

## License
MIT
