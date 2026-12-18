"""
Downloads Chicago incident data (2018 onwards, inside the map area) from the City of Chicago
open-data API into data/raw/crimes.csv.

It downloads ONE MONTH AT A TIME (small, fast queries) and keeps each month in
data/raw/parts/. If it stops, just run it again: finished months are skipped.
Optional: set SODA_APP_TOKEN (free from the portal) to avoid throttling.

Run from project root:  python scripts/download_data.py
If it keeps failing, export "Crimes - 2001 to Present" as CSV from the Chicago Data Portal
and save it as data/raw/crimes.csv instead (train.py reads only Date, Latitude, Longitude).
"""
import csv
import glob
import os
import sys
import time
from datetime import date

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
from config import BBOX, CSV_PATH  # noqa: E402

URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"
PAGE = 50000
RETRIES = 6
START = (2018, 1)
PARTS = os.path.join(os.path.dirname(CSV_PATH) or ".", "parts")


def months(end: date):
    y, m = START
    while (y, m) <= (end.year, end.month):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        yield f"{y}-{m:02d}", f"{y}-{m:02d}-01T00:00:00.000", f"{ny}-{nm:02d}-01T00:00:00.000"
        y, m = ny, nm


def get_page(client, params):
    """GET one page, retrying on timeouts, network errors and 429/5xx responses."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = client.get(URL, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            if attempt == RETRIES:
                raise
            wait = 5 * attempt
            print(f"  attempt {attempt} failed ({type(e).__name__}: {e}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def download_month(client, label, start, end):
    south, north, west, east = BBOX
    where = (f"date >= '{start}' AND date < '{end}' AND latitude between {south} and {north} "
             f"AND longitude between {west} and {east}")
    out, offset = [], 0
    while True:
        rows = get_page(client, {"$select": "date,latitude,longitude", "$where": where,
                                 "$order": "date", "$limit": PAGE, "$offset": offset})
        out += [[x["date"], x["latitude"], x["longitude"]] for x in rows
                if "date" in x and "latitude" in x and "longitude" in x]
        if len(rows) < PAGE:
            return out
        offset += PAGE


def download(client, end=None, path=CSV_PATH):
    end = end or date.today()
    os.makedirs(PARTS, exist_ok=True)
    for label, start, stop in months(end):
        part = os.path.join(PARTS, f"{label}.csv")
        if os.path.exists(part):
            continue                                    # finished earlier: resume
        rows = download_month(client, label, start, stop)
        with open(part + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows(rows)
        os.replace(part + ".tmp", part)
        print(f"{label}: {len(rows):,} rows", flush=True)

    total, first, last = 0, None, None
    with open(path, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["Date", "Latitude", "Longitude"])
        for part in sorted(glob.glob(os.path.join(PARTS, "*.csv"))):
            with open(part, newline="") as f:
                for row in csv.reader(f):
                    w.writerow(row)
                    total += 1
                    first = row[0] if first is None or row[0] < first else first
                    last = row[0] if last is None or row[0] > last else last
    return total, first, last


if __name__ == "__main__":
    try:
        with httpx.Client(timeout=120, headers=(
                {"X-App-Token": os.environ["SODA_APP_TOKEN"]} if os.environ.get("SODA_APP_TOKEN") else {})) as c:
            total, first, last = download(c)
    except Exception as e:
        sys.exit(f"\nDownload failed: {type(e).__name__}: {e}\nRun the script again to resume where it "
                 "stopped, or export the CSV manually and save it as data/raw/crimes.csv.")
    if not total:
        sys.exit("No rows were downloaded. Check your internet connection and try again.")
    print(f"\nSaved {total:,} rows to {CSV_PATH} ({first[:10]} -> {last[:10]})")
    if total < 200_000 or last[:4] < str(date.today().year - 1):
        print("WARNING: this looks short for 2018 onwards. Expect roughly 500,000+ rows reaching "
              "the current year. Re-run to resume, or use the manual CSV export.")