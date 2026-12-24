"""Polite HTTP fetching + main-text extraction.

- Per-host throttle so we never hammer a site.
- robots.txt is honoured (cached per host).
- Hosts that answer with a bot wall (401/403/429 or a JS-challenge page) are
  remembered for the rest of the run and skipped, so one blocked publisher does
  not cost a timeout per article.
- trafilatura extracts the article body (drops nav, ads, comments).
"""
import logging
import re
import time
import urllib.robotparser
from urllib.parse import urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup

from rag import settings

log = logging.getLogger(__name__)

_session = requests.Session()
_session.headers.update({"User-Agent": settings.BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"})
_last_hit: dict[str, float] = {}
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
_blocked_hosts: set[str] = set()

_BOT_WALL = re.compile(r"enable (js|javascript)|are you a robot|access denied|captcha", re.I)


def _throttle(host: str, delay: float):
    wait = _last_hit.get(host, 0) + delay - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_hit[host] = time.time()


def _allowed(url: str, ua: str) -> bool:
    p = urlparse(url)
    host = p.netloc
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = _session.get(f"{p.scheme}://{host}/robots.txt", timeout=settings.HTTP_TIMEOUT)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            _robots[host] = rp
        except requests.RequestException:
            _robots[host] = None  # unreachable robots.txt -> treat as allowed
    rp = _robots[host]
    return True if rp is None else rp.can_fetch(ua, url)


def get(url: str, *, headers: dict | None = None, delay: float | None = None,
        check_robots: bool = True) -> requests.Response | None:
    """GET with throttle/robots/bot-wall handling. Returns None on any failure."""
    host = urlparse(url).netloc
    if host in _blocked_hosts:
        return None
    ua = (headers or {}).get("User-Agent", settings.BROWSER_UA)
    if check_robots and not _allowed(url, ua):
        log.info("robots.txt disallows %s", url)
        return None
    _throttle(host, settings.PER_DOMAIN_DELAY if delay is None else delay)
    try:
        r = _session.get(url, headers=headers, timeout=settings.HTTP_TIMEOUT)
    except requests.RequestException as e:
        log.debug("fetch failed %s: %s", url, e)
        return None
    if r.status_code in (401, 403, 429) or (r.status_code == 202 and not r.text):
        _blocked_hosts.add(host)
        log.info("host %s blocks scripted access (HTTP %s); skipping it this run", host, r.status_code)
        return None
    if r.status_code != 200:
        return None
    return r


def extract_article(url: str) -> str | None:
    """Return the cleaned article body, or None if unavailable/too short."""
    r = get(url)
    if r is None:
        return None
    text = trafilatura.extract(r.text, include_comments=False, include_tables=False, favor_precision=True)
    if not text or len(text) < settings.MIN_FULLTEXT_CHARS:
        if text and _BOT_WALL.search(text):
            _blocked_hosts.add(urlparse(url).netloc)
        return None
    return text


def html_to_text(html: str) -> str:
    """Plain-text rendering for SEC filings (iXBRL/HTML), whitespace-normalised."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    text = soup.get_text(" ")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()
