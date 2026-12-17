import pytest
import src.db as db
import config


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def test_db_file_created(tmp_path):
    assert (tmp_path / "test.db").exists()


def test_add_and_list_ticker():
    db.add_ticker("aapl")
    db.add_ticker("AAPL")  # duplicate ignored
    assert db.list_tickers() == ["AAPL"]


def test_report_roundtrip():
    db.save_report("AAPL", "HOLD", 1.0, 0.4, 150, 160, 200, ["reason a"])
    r = db.latest_report("AAPL")
    assert r["posture"] == "HOLD" and r["sell_zone"] == 200


def test_latest_report_none():
    assert db.latest_report("NOPE") is None