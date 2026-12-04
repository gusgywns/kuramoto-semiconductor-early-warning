"""SEC EDGAR 공시 문서 조회 도구 (a_ij 표 수집용).

- 목록: list_filings('AMAT', forms=('10-K','10-Q'), start='2016-01-01', end='2026-11-17')
- 본문: get_text(url)  -> HTML을 일반 텍스트로 변환 (로컬 캐시 사용)
- 검색: find_customer_snippets(text) -> 고객 매출 집중 공시 후보 문단

SEC 접속 규칙(초당 10건 이하)을 지키기 위해 요청 사이에 1.2초 대기한다.
캐시는 OneDrive 밖(EDGAR_CACHE 환경변수, 기본: 사용자 임시폴더)에 둔다.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

UA = {"User-Agent": "KHU-AppliedMath-Student research-contact@example.com",
      "Accept-Encoding": "gzip, deflate"}
CACHE = Path(os.environ.get(
    "EDGAR_CACHE",
    Path(os.environ.get("TEMP", "/tmp")) / "edgar_cache_kuramoto"))
CACHE.mkdir(parents=True, exist_ok=True)
SLEEP = 1.2

CIK = {  # S 10개사 (SEC company_tickers.json 기준)
    "ICHR": 1652535, "UCTT": 1275014, "AEIS": 927003, "FORM": 1039399,
    "AMKR": 1047127, "AMAT": 6951, "LRCX": 707549, "MU": 723125,
    "INTC": 50863, "QCOM": 804328,
}

_last = [0.0]


def _get(url: str) -> bytes:
    key = hashlib.sha1(url.encode()).hexdigest()
    p = CACHE / key
    if p.exists():
        return p.read_bytes()
    for attempt in range(5):
        wait = SLEEP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = requests.get(url, headers=UA, timeout=60)
        if r.status_code == 200:
            p.write_bytes(r.content)
            return r.content
        if r.status_code in (429, 503):
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"failed: {url}")


def cik_of(ticker: str) -> int:
    if ticker in CIK:
        return CIK[ticker]
    data = json.loads(_get("https://www.sec.gov/files/company_tickers.json"))
    for v in data.values():
        if v["ticker"].upper() == ticker.upper():
            return int(v["cik_str"])
    raise KeyError(ticker)


def list_filings(ticker: str, forms=("10-K", "10-Q"), start="2016-01-01",
                 end="2026-11-17", include_amend=True):
    """Return list of dicts: form, filing_date, report_date, accession, url, index_url."""
    cik = cik_of(ticker)
    sub = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    blocks = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        blocks.append(json.loads(_get("https://data.sec.gov/submissions/" + f["name"])))
    out = []
    want = set(forms) | ({f + "/A" for f in forms} if include_amend else set())
    for b in blocks:
        for i, form in enumerate(b["form"]):
            if form not in want:
                continue
            fd = b["filingDate"][i]
            if not (start <= fd <= end):
                continue
            acc = b["accessionNumber"][i]
            accn = acc.replace("-", "")
            doc = b["primaryDocument"][i]
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}"
            out.append({"form": form, "filing_date": fd,
                        "report_date": b["reportDate"][i], "accession": acc,
                        "url": f"{base}/{doc}", "index_url": f"{base}/{acc}-index.htm"})
    out.sort(key=lambda d: d["filing_date"])
    return out


def get_text(url: str) -> str:
    raw = _get(url)
    import warnings
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    html = raw.decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    txt = soup.get_text(" ")
    txt = txt.replace("\xa0", " ")
    txt = re.sub(r"[ \t\r\f\v]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    return txt


_PAT = re.compile(
    r"(\d{1,2}(?:\.\d)?\s?%|ten percent|10 percent|more than 10|greater than 10|"
    r"in excess of 10|largest customer|significant customer|major customer|"
    r"customer concentration|concentration of credit)", re.I)
_CUST = re.compile(r"(customer|revenue|net sales|net revenue|sales to)", re.I)


def find_customer_snippets(text: str, width: int = 450, max_hits: int = 60):
    """Paragraph-ish windows that mention a percentage AND customer/revenue words."""
    hits, last_end = [], -1
    for m in _PAT.finditer(text):
        s, e = max(0, m.start() - width), min(len(text), m.end() + width)
        if s < last_end:
            continue
        win = text[s:e]
        if _CUST.search(win) and re.search(r"customer", win, re.I):
            hits.append((s, win.replace("\n", " ")))
            last_end = e
        if len(hits) >= max_hits:
            break
    return hits


def section_of(text: str, pos: int) -> str:
    """Best-effort label of the Item / Note heading preceding position pos."""
    head = text[:pos]
    items = list(re.finditer(r"\n\s*(Item\s+\d+[A-Z]?\.?[^\n]{0,80})", head, re.I))
    notes = list(re.finditer(r"\n\s*((?:Note|NOTE)\s+\d+[^\n]{0,80})", head))
    lab = []
    if items:
        lab.append(items[-1].group(1).strip())
    if notes and (not items or notes[-1].start() > items[-1].start()):
        lab.append(notes[-1].group(1).strip())
    return " / ".join(lab)


if __name__ == "__main__":
    # 사용 예: python edgar_tools.py AMAT 10-K
    tk = sys.argv[1]
    forms = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("10-K", "10-Q")
    for f in list_filings(tk, forms):
        print(f["form"], f["filing_date"], f["report_date"], f["url"])
