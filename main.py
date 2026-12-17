from src.data import fetch_history
import argparse
import logging
from config import BASE_DIR,DB_PATH
import src.db as db
from testing.test_analyst import test_bullish_is_accumulate, test_bearish_is_avoid, test_volatility_pref_respected

def main():
    p = argparse.ArgumentParser(prog="stockwatch")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    a = sub.add_parser("add"); a.add_argument("ticker")
    rm = sub.add_parser("remove"); rm.add_argument("ticker")
    sub.add_parser("list")
    r = sub.add_parser("analyze"); r.add_argument("ticker", nargs="?")
    args = p.parse_args()


    db.init_db()  # safe to call every time (CREATE TABLE IF NOT EXISTS)

    if args.cmd == "init":
        print(f"DB ready at {DB_PATH}")
    elif args.cmd == "add":
        db.add_ticker(args.ticker)
        print("added", args.ticker.upper())
    elif args.cmd == "remove":
        db.remove_ticker(args.ticker)
        print("removed", args.ticker.upper())
    elif args.cmd == "list":
        print(db.list_tickers())
    elif args.cmd == "analyze":
        from src.analyst import run_analyst
        for t in ([args.ticker.upper()] if args.ticker else db.list_tickers()):
            run_analyst(t)


if __name__ == "__main__":
    
    main()