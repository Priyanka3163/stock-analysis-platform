from pathlib import Path
import requests
import json
import os
import time

# SEC configuration
BASE_URL = "https://www.sec.gov"
HEADERS = {"User-Agent": os.getenv("SEC_USER_AGENT", "stock-agents research vmanya708@gmail.com")}

# Anchor to this file, not the working directory, so rag/data/company_tickers.json
# is found whether you run from the repo root or from rag/.
DATA_DIR = Path(__file__).resolve().parent / "data"
TICKER_FILE = DATA_DIR / "company_tickers.json"
SUBMISSIONS_DIR = DATA_DIR / "submissions"


# Generic JSON cache
def get_cached_json(url, filepath, max_age_days=7):
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Check whether cached data exists and is fresh
    if filepath.is_file():
        age = time.time() - filepath.stat().st_mtime

        if age < max_age_days * 86400:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)

    # Fetch fresh data
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    data = response.json()

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    return data


# Get company ticker mapping
def get_company_tickers(repopulate=False):
    if repopulate and TICKER_FILE.exists():
        TICKER_FILE.unlink()

    url = f"{BASE_URL}/files/company_tickers.json"

    return get_cached_json(url, TICKER_FILE, max_age_days=30)


# Find company using ticker or company name
def find_company_cik(search_term):
    data = get_company_tickers()

    search_term = search_term.strip().upper()

    companies = list(data.values())

    # Exact ticker match first
    for company in companies:
        if company["ticker"].upper() == search_term:
            return company

    # Company name match
    for company in companies:
        if search_term in company["title"].upper():
            return company

    return None


# Fetch SEC company submissions using CIK
def get_company_submissions(search_term):
    company = find_company_cik(search_term)

    if company is None:
        print("Company not found")
        return None

    cik = str(company["cik_str"]).zfill(10)

    url = f"https://data.sec.gov/submissions/CIK{cik}.json"

    filepath = SUBMISSIONS_DIR / f"CIK{cik}.json"

    submissions = get_cached_json(
        url,
        filepath,
        max_age_days=1
    )

    return submissions


# Example
if __name__ == "__main__":
    company = find_company_cik("Apple")

    if company:
        print("Company:", company["title"])
        print("Ticker:", company["ticker"])
        print("CIK:", company["cik_str"])

        submissions = get_company_submissions("Apple")

        if submissions:
            print("\nCompany submissions retrieved!")
            print(submissions["name"])
