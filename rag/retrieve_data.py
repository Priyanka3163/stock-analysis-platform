from pathlib import Path  
import requests
import json

url = 'https://www.sec.gov/files/company_tickers.json'
headers = { 'User-Agent': 'vmanay708@gmail.com' }

filepath = Path(__file__).parent / 'data' / 'company_tickers.json'


def get_company_tickers(url: str = url, headers: dict = headers, filepath: Path = filepath, repopulate: bool = False):
    if not filepath.is_file():
        filepath.touch()

    if filepath.stat().st_size == 0 or repopulate:
        r =  requests.get(url, headers = headers)
        print(r.status_code)
        if r.status_code == 200:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(r.json(), f, indent = 4)


def find_company_cik(company_name: str, filepath: Path = filepath):
    data = json.load(open(filepath, 'r', encoding='utf-8'))
    print(data.values())

find_company_cik("Apple", filepath)