"""22단계: 다른 테마주에 같은 지수(V = Var30[r])를 적용해 랠리 붕괴 고점일과 경보일을 그린다.

설정은 보고서와 같다: 5~20일 대역 인과 위상(ecHT), 30거래일 분산, 경보 = 직전 252일 90% 분위수 초과,
랠리 붕괴 = 기준 지수가 앞선 저점 대비 +30% 뒤 고점 대비 -15%, 고점일 2017-01-01 이후.
기준 지수: 미국은 테마 ETF, 한국은 구성 종목 동일가중 지수(일간 로그수익률 평균을 누적).
한국 종목은 코드에 .KS 와 .KQ 를 모두 시도해 유효 이력이 긴 쪽을 쓴다.
r 은 그날 위상이 있는 종목이 max(5, 구성 종목의 40%) 이상인 날만 계산한다.

사용: python 22_theme_scan.py            (다운로드 + 계산 + 그림)
      python 22_theme_scan.py --cached   (저장된 주가로 계산 + 그림)
결과: data/themes/prices_<시장>_<테마>.csv, results/themes/<시장>_<테마>_{series,events}.csv,
      results/themes/summary.json, figures/theme_us.png/pdf, figures/theme_kr.png/pdf
"""
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

from common import (C_INK, C_INK2, C_ORANGE, FIG, RES, ROOT, alarms, detect_events, load_cfg, order_parameter,
                    phases, rolling_var, setup_matplotlib)

cfg = load_cfg()
BAND = cfg["phase"]["bands_days"]["main"]
START, END = "2016-01-01", date.today().isoformat()
A0 = pd.Timestamp("2017-01-01")
DATA = ROOT / "data" / "themes"; DATA.mkdir(parents=True, exist_ok=True)
OUT = RES / "themes"; OUT.mkdir(parents=True, exist_ok=True)
CACHED = "--cached" in sys.argv

THEMES = {
    "us": {
        "battery": dict(label="2차전지·리튬", index="LIT", tickers=[
            "ALB", "SQM", "LAC", "SGML", "ENS", "TSLA", "QS", "EOSE", "MVST", "ENVX", "SLDP", "FLNC", "PLL",
            "LAAC", "ABAT"]),
        "bio": dict(label="바이오", index="XBI", tickers=[
            "VRTX", "REGN", "BIIB", "GILD", "AMGN", "ALNY", "INCY", "EXEL", "NBIX", "SRPT", "BMRN", "IONS",
            "UTHR", "HALO", "EXAS", "NTRA", "INSM", "CRSP", "BEAM", "MRNA", "ARWR", "RARE", "ACAD", "FOLD", "PTCT"]),
        "defense": dict(label="방산", index="ITA", tickers=[
            "LMT", "RTX", "NOC", "GD", "BA", "LHX", "HII", "TXT", "TDG", "HWM", "AXON", "HEI", "CW", "LDOS",
            "KTOS", "AVAV", "MRCY", "BWXT", "SAIC", "CACI", "TDY", "ESLT"]),
        "solar": dict(label="태양광·신재생", index="TAN", tickers=[
            "FSLR", "ENPH", "SEDG", "RUN", "ARRY", "SHLS", "CSIQ", "JKS", "DQ", "NEE", "BEP", "CWEN", "ORA",
            "PLUG", "BE", "FCEL", "HASI", "NXT"]),
    },
    "kr": {
        "battery": dict(label="2차전지", index=None, tickers={
            "006400": "삼성SDI", "051910": "LG화학", "096770": "SK이노베이션", "003670": "포스코퓨처엠",
            "247540": "에코프로비엠", "086520": "에코프로", "066970": "엘앤에프", "278280": "천보",
            "005070": "코스모신소재", "011790": "SKC", "020150": "롯데에너지머티리얼즈", "078600": "대주전자재료",
            "121600": "나노신소재", "093370": "후성", "005490": "POSCO홀딩스", "001570": "금양", "137400": "피엔티",
            "222080": "씨아이에스", "373220": "LG에너지솔루션", "348370": "엔켐"}),
        "bio": dict(label="바이오", index=None, tickers={
            "207940": "삼성바이오로직스", "068270": "셀트리온", "000100": "유한양행", "128940": "한미약품",
            "006280": "녹십자", "069620": "대웅제약", "185750": "종근당", "326030": "SK바이오팜",
            "196170": "알테오젠", "028300": "HLB", "298380": "에이비엘바이오", "141080": "리가켐바이오",
            "086900": "메디톡스", "145020": "휴젤", "000250": "삼천당제약", "087010": "펩트론",
            "039200": "오스코텍", "009420": "한올바이오파마", "170900": "동아에스티", "003850": "보령",
            "237690": "에스티팜", "302440": "SK바이오사이언스"}),
        "defense": dict(label="방산", index=None, tickers={
            "012450": "한화에어로스페이스", "079550": "LIG넥스원", "047810": "한국항공우주", "064350": "현대로템",
            "272210": "한화시스템", "103140": "풍산", "010820": "퍼스텍", "065450": "빅텍", "013810": "스페코",
            "003570": "SNT다이내믹스", "005870": "휴니드", "214430": "아이쓰리시스템", "077970": "STX엔진",
            "099320": "쎄트렉아이"}),
        "solar": dict(label="태양광·신재생", index=None, tickers={
            "009830": "한화솔루션", "010060": "OCI홀딩스", "112610": "씨에스윈드", "018000": "유니슨",
            "034020": "두산에너빌리티", "100090": "SK오션플랜트", "100130": "동국S&C", "011930": "신성이엔지",
            "322000": "HD현대에너지솔루션", "095910": "에스에너지", "298040": "효성중공업", "297090": "씨에스베어링",
            "336260": "두산퓨얼셀"}),
    },
}


TOP10 = "--top10" in sys.argv
SFX = "_top10" if TOP10 else ""


def market_caps():
    """현재 시가총액(yfinance fast_info). data/themes/marketcap.json 에 저장해 재사용한다."""
    path = DATA / "marketcap.json"
    if path.exists():
        return json.load(open(path, encoding="utf8"))
    import yfinance as yf
    caps = {}
    for mkt, themes in THEMES.items():
        for spec in themes.values():
            for t in spec["tickers"]:
                cands = [t] if mkt == "us" else [t + ".KS", t + ".KQ"]
                best = None
                for s in cands:
                    try:
                        v = yf.Ticker(s).fast_info["marketCap"]
                    except Exception:
                        v = None
                    if v and np.isfinite(v) and (best is None or v > best):
                        best = float(v)
                caps[f"{mkt}:{t}"] = best
    json.dump(caps, open(path, "w", encoding="utf8"), indent=1)
    return caps


def download(tickers):
    import yfinance as yf
    raw = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False, threads=True,
                      group_by="column")
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.reindex(columns=tickers)


def get_prices(mkt, key, spec):
    path = DATA / f"prices_{mkt}_{key}.csv"
    if (CACHED or TOP10) and path.exists():      # 상위 10개는 전체 목록 주가에서 골라 쓴다
        return pd.read_csv(path, index_col=0, parse_dates=True)
    if mkt == "us":
        px = download(spec["tickers"] + [spec["index"]])
    else:
        codes = list(spec["all_tickers"] if "all_tickers" in spec else spec["tickers"])
        both = download([c + ".KS" for c in codes] + [c + ".KQ" for c in codes])
        cols = {}
        for c in codes:
            ks, kq = both[c + ".KS"], both[c + ".KQ"]
            cols[c] = ks if ks.notna().sum() >= kq.notna().sum() else kq
        px = pd.DataFrame(cols)
    px.index.name = "date"
    px.to_csv(path, float_format="%.6f")
    return px


def run(mkt, key, spec):
    px = get_prices(mkt, key, spec)
    names = spec["tickers"] if isinstance(spec["tickers"], dict) else {t: t for t in spec["tickers"]}
    cols = [c for c in names if c in px.columns and px[c].notna().sum() > 300]
    dropped = [c for c in names if c not in cols]
    if mkt == "us":
        cal = px[spec["index"]].dropna().index
    else:
        cal = px.index[px[cols].notna().sum(axis=1) >= 0.5 * px[cols].notna().any().sum()]
    px = px.loc[cal]
    ret = np.log(px[cols]).diff()
    if mkt == "us":
        idx = px[spec["index"]]
    else:
        idx = np.exp(ret.mean(axis=1).fillna(0).cumsum()) * 100     # 동일가중 지수
    th = phases(ret, cols, BAND, "causal", cfg)
    min_n = max(5, int(np.ceil(0.4 * len(cols))))
    r = order_parameter(th, min_n=min_n)["r"]
    V = rolling_var(r, 30)
    al = alarms(V, 252, 0.9, 252)
    ev, _ = detect_events(idx.dropna(), 0.30, 0.15)
    ev = ev[ev["peak_date"] >= A0].reset_index(drop=True) if len(ev) else ev
    pos = {d: i for i, d in enumerate(cal)}
    alv = al.to_numpy()
    hits = []
    for _, e in ev.iterrows():
        c = pos[e["peak_date"]]
        seg = alv[max(c - 60, 0):c]
        hits.append(np.nan if (c - 60 < 0 or np.isnan(seg).any()) else float(np.nansum(seg) > 0))
    if len(ev):
        ev["alarm_hit_60"] = hits
        ev.index = [f"E{k+1}" for k in range(len(ev))]
    pd.DataFrame({"index": idx, "r": r, "V": V, "alarm": al}).to_csv(OUT / f"{mkt}_{key}{SFX}_series.csv",
                                                                     float_format="%.6f")
    ev.to_csv(OUT / f"{mkt}_{key}{SFX}_events.csv", index_label="event", date_format="%Y-%m-%d", float_format="%.4f")
    h = np.array(hits, float)
    info = dict(label=spec["label"], index=spec["index"] or "동일가중", n_stocks=len(cols), used=cols,
                dropped=dropped, min_n=min_n, first_r=str(r.first_valid_index().date()) if r.notna().any() else None,
                first_alarm_possible=str(al.first_valid_index().date()) if al.notna().any() else None,
                n_events=int(len(ev)), n_eval=int(np.sum(~np.isnan(h))), n_hit=int(np.nansum(h)),
                n_alarm_days=int(np.nansum(alv)), mean_r=float(r.mean()))
    print(f"[{mkt} {spec['label']}] 종목 {len(cols)}개 (빠짐 {dropped}), r 시작 {info['first_r']}, "
          f"붕괴 {info['n_events']}건, 적중 {info['n_hit']}/{info['n_eval']}, 평균 r {info['mean_r']:.2f}")
    return dict(info=info, idx=idx, al=al, ev=ev, names=names)


if TOP10:
    caps = market_caps()
    for mkt, themes in THEMES.items():
        for key, spec in themes.items():
            px0 = get_prices(mkt, key, spec)
            ok = [t for t in spec["tickers"] if t in px0.columns and px0[t].notna().sum() > 300
                  and caps.get(f"{mkt}:{t}")]
            top = sorted(ok, key=lambda t: -caps[f"{mkt}:{t}"])[:10]
            spec["all_tickers"] = spec["tickers"]
            spec["tickers"] = top if mkt == "us" else {t: spec["tickers"][t] for t in top}
            nm = spec["tickers"] if mkt == "kr" else {t: t for t in top}
            print(f"[{mkt} {spec['label']}] 시총 상위 10: " + ", ".join(
                f"{nm[t]}({caps[f'{mkt}:{t}'] / (1e12 if mkt == 'kr' else 1e9):.1f}{'조원' if mkt == 'kr' else 'B$'})"
                for t in top))

res = {mkt: {k: run(mkt, k, s) for k, s in themes.items()} for mkt, themes in THEMES.items()}
json.dump({m: {k: v["info"] for k, v in d.items()} for m, d in res.items()},
          open(OUT / f"summary{SFX}.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

# ---------------- 그림: 시장별 4개 패널 ----------------
plt = setup_matplotlib()
import matplotlib.transforms as mtrans
for mkt, title in (("us", "미국"), ("kr", "한국")):
    fig, axs = plt.subplots(4, 1, figsize=(7.4, 8.6), sharex=True)
    for ax, (key, d) in zip(axs, res[mkt].items()):
        info, idx, al, ev = d["info"], d["idx"], d["al"], d["ev"]
        ax.plot(idx.index, idx.values, color=C_INK, lw=1.0)
        ax.set_yscale("log")
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        ad = al[al == 1].index
        ax.vlines(ad, 0.0, 0.06, transform=tr, color=C_ORANGE, lw=0.6, label="경보일")
        for k, (e, row) in enumerate(ev.iterrows()):
            hit = row.get("alarm_hit_60", np.nan)
            ax.axvline(row["peak_date"], color="#c0392b", lw=0.9, ls="--", label="랠리 붕괴 고점" if k == 0 else None)
            ax.text(row["peak_date"], 0.97, e + ("✓" if hit == 1 else ("✗" if hit == 0 else "")), transform=tr,
                    fontsize=6.5, ha="center", va="top", color="#c0392b")
        ax.set_title(f"{info['label']} (기준: {info['index']}, 종목 {info['n_stocks']}개) — 붕괴 {info['n_events']}건, "
                     f"고점 전 60일 경보 적중 {info['n_hit']}/{info['n_eval']}", fontsize=8.5)
        ax.set_xlim(pd.Timestamp("2016-01-01"), idx.index.max())
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{title} 테마{' (시총 상위 10개)' if TOP10 else ''}: 랠리 붕괴 고점일(빨간 점선)과 경보일(주황 눈금)  ✓=고점 전 60일 안 경보, ✗=없음",
                 fontsize=9.5, y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / f"theme_{mkt}{SFX}.pdf"); fig.savefig(FIG / f"theme_{mkt}{SFX}.png")
print("저장 완료")
