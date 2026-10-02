"""Download the approved HMDA slice: NY, 2025, home purchase, approved (1) vs denied (3)."""
import pathlib, urllib.request

URL = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
       "?states=NY&years=2025&actions_taken=1,3&loan_purposes=1")
OUT = pathlib.Path("data/raw/hmda_ny_2025.csv")

OUT.parent.mkdir(parents=True, exist_ok=True)
print("Downloading... (can take a few minutes)")
urllib.request.urlretrieve(URL, OUT)
print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")