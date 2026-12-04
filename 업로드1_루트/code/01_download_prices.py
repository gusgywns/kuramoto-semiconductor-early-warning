"""1단계: yfinance 수정종가 다운로드.

G(31개) + ^SOX + E(t) 후보(a_ij 표에서 결정, 기본 AAPL)를 2016-01-01 ~ 2026-11-17 로 받는다.
결과: data/prices_adjclose.csv, data/prices_meta.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "code" / "config.yaml", encoding="utf8"))
d = cfg["data"]

extra = ["AAPL"]
aij = ROOT / "data" / "aij_table.csv"
if aij.exists():  # E(t) 노드가 정해졌으면 추가
    t = pd.read_csv(aij)
    extra += sorted(set(t.loc[t["role"] == "E", "customer_ticker"].dropna()))
extra += sys.argv[1:]
tickers = list(dict.fromkeys(d["G"] + [d["crash_index"]] + extra))

end_excl = (pd.Timestamp(d["price_end_inclusive"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
raw = yf.download(tickers, start=d["price_start"], end=end_excl, auto_adjust=True,
                  progress=False, threads=True, group_by="column")
px = raw["Close"][tickers]
px.index = pd.to_datetime(px.index).tz_localize(None)
px.index.name = "date"
px = px.loc[: d["price_end_inclusive"]]
px.to_csv(ROOT / "data" / "prices_adjclose.csv", float_format="%.6f")

meta = {
    "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "yfinance_version": yf.__version__,
    "auto_adjust": True,
    "start": d["price_start"], "end_inclusive": d["price_end_inclusive"],
    "tickers": tickers,
    "first_valid": {c: str(px[c].first_valid_index().date()) for c in tickers},
    "last_valid": {c: str(px[c].last_valid_index().date()) for c in tickers},
    "n_missing_after_first": {c: int(px[c].loc[px[c].first_valid_index():].isna().sum()) for c in tickers},
    "n_valid_total": {c: int(px[c].notna().sum()) for c in tickers},
    "n_rows": int(len(px)),
    "source_url": "https://finance.yahoo.com/ (via yfinance; adjusted close = split & dividend adjusted)",
}
json.dump(meta, open(ROOT / "data" / "prices_meta.json", "w", encoding="utf8"), indent=1)
print(px.shape, px.index.min().date(), px.index.max().date())
# 가용성 검사: 분석 시작 전에 유효 수익률 250개를 못 채우는 종목 경고 (예: QRVO — 합병 후 이력 삭제)
pre = px.loc[: d["analysis_start"]].notna().sum()
short = [c for c in tickers if pre[c] < cfg["phase"]["warmup_valid_returns"]]
if short:
    print("WARNING: analysis_start 이전 이력이 부족하거나 없는 종목:", {c: int(pre[c]) for c in short},
          "(ICHR는 2016-12 상장이라 정상; 나머지는 config changelog 참고)")
for c in tickers:
    print(f"{c:6s} first={meta['first_valid'][c]} last={meta['last_valid'][c]} missing={meta['n_missing_after_first'][c]}")
