from pathlib import Path  
import requests
import json
from dotenv import load_dotenv

url = 'https://www.sec.gov/files/company_tickers.json'
user_email = load_dotenv().get('EMAIL')
if not user_email:
    print("Error: EMAIL environment variable is not set")
headers = { 'User-Agent': user_email }

filepath = Path(__file__).parent / 'data' 
ticker_file = filepath/ 'company_tickers.json'


def get_company_tickers(url: str = url, headers: dict = headers, filepath: Path = filepath, repopulate: bool = False):
    if ticker_file.is_file() and not repopulate:
        with open(ticker_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    if filepath.stat().st_size == 0 or repopulate:
        r =  requests.get(url, headers = headers,timeout=30)
        r.raise_for_status()
        print(r.status_code)
        data = r.json()
        if r.status_code == 200:
            filepath.mkdir(parents=True, exist_ok=True)
            with open(ticker_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent = 4)
        return data

def find_company_cik(ticker: str):
    for company in get_company_tickers().values():
        if company["ticker"].upper() == ticker.upper():
            return company['cik_str']

find_company_cik("AAPL")