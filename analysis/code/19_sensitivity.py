"""19단계: 설정 민감도 — 경보 기준 기간, 랠리·붕괴 기준을 바꿔도 결과가 유지되나.

지수는 보고서 그대로 V = Var30[r] (5~20일 대역, 인과 위상).
(1) 경보 기준선 기간 L = 125 / 252(보고서) / 500 거래일 (사건은 보고서와 같음)
(2) 랠리 상승률 × 붕괴 하락률 = {25, 30, 35}% × {10, 15, 20}% (경보 기준 252일)
각 설정: 사건 수, 고점 전 20거래일 V 증가율과 p(무작위 날짜 5,000묶음), 경보 적중 / 평가 수,
         무작위 날짜 적중률 p0, 이항 p, 원형 이동 p.
난수는 보고서와 같은 순서(r 사건연구용 추첨 → V 추첨)로 써서 보고서 설정에서 같은 값이 나오게 했다.
결과: results/sensitivity.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binom

from common import RES, alarms, detect_events, load_cfg, load_prices, rolling_var

cfg = load_cfg()
es = cfg["event_study"]
Q = cfg["alarm"]["quantile"]
B = es["random_draws"]
SEED = cfg["meta"]["random_seed"]
L0, L1 = es["window"]
lags = np.arange(L0, L1 + 1)
PRE = es["pre_window"]
a, b = es["alarm_hit_windows"]["lead"]

px = load_prices(cfg)
sox = px[cfg["events"]["series"]]
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
dates = op.index
pos = {d: i for i, d in enumerate(dates)}
A0 = pd.Timestamp(cfg["data"]["analysis_start"])
r = op["r_causal_main"].to_numpy()
V = rolling_var(op["r_causal_main"], 30)
x = V.to_numpy()


def window_matrix(v, centers):
    idx = centers[:, None] + lags[None, :]
    ok = (idx >= 0) & (idx < len(v))
    out = np.full(idx.shape, np.nan)
    out[ok] = v[idx[ok]]
    return out


def eligible(v):
    valid = np.where(~np.isnan(v))[0]
    el = np.arange(valid.min() - L0, valid.max() - L1 + 1)
    return el[~np.isnan(window_matrix(v, el)).any(axis=1)]


el_r, el_v = eligible(r), eligible(x)


def seg_mean(M, w):
    cols = (lags >= w[0]) & (lags <= w[1])
    return np.nanmean(M[:, cols], axis=1)


def run(ev_pos, L):
    K = len(ev_pos)
    rng = np.random.default_rng(SEED)
    _ = [rng.choice(len(el_r), K, replace=False) for _ in range(B)]       # 보고서 난수 순서
    draws = np.array([rng.choice(len(el_v), K, replace=False) for _ in range(B)])
    obs = float(np.nanmean(seg_mean(window_matrix(x, ev_pos), PRE)))
    null = seg_mean(window_matrix(x, el_v), PRE)[draws].mean(axis=1)
    p_pre = float((np.sum(null >= obs) + 1) / (B + 1))
    al = alarms(V, L, Q, L).to_numpy()

    def hit(arr, c):
        if c + a < 0 or c + b >= len(arr):
            return np.nan
        s = arr[c + a: c + b + 1]
        return np.nan if np.isnan(s).any() else float(np.nansum(s) > 0)

    eh = np.array([hit(al, c) for c in ev_pos])
    n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
    p0 = float(np.nanmean([hit(al, c) for c in el_v]))
    okr = np.where(~np.isnan(al))[0]
    lo, hi = okr.min(), okr.max() + 1
    seg = al[lo:hi]
    rs = np.random.default_rng(SEED)
    sh = []
    for k in rs.integers(60, (hi - lo) - 60, 5000):
        als = np.full_like(al, np.nan); als[lo:hi] = np.roll(seg, k)
        sh.append(np.nansum([hit(als, c) for c in ev_pos]))
    return dict(n_events=K, up_pct=100 * (obs / null.mean() - 1), p_pre=p_pre, n_hit=n_hit, n_eval=n_ok, p0=p0,
                binom_p=float(binom.sf(n_hit - 1, n_ok, p0)) if n_ok else np.nan,
                circ_p=float((np.sum(np.array(sh) >= n_hit) + 1) / (len(sh) + 1)) if n_ok else np.nan)


def events(rise, drop):
    ev, _ = detect_events(sox, rise, drop)
    ev = ev[ev["peak_date"] >= A0]
    return np.array([pos[d] for d in ev["peak_date"] if d in pos])


out = {"lookback": {}, "thresholds": {}}
base_ev = events(cfg["events"]["rally_rise"], cfg["events"]["crash_drop"])
print("기준 사건 수:", len(base_ev))
print("\n(1) 경보 기준 기간")
for L in (125, 252, 500):
    res = run(base_ev, L)
    out["lookback"][L] = res
    print(f"  L={L}: 고점 전 V {res['up_pct']:+.0f}% (p {res['p_pre']:.3f}), 적중 {res['n_hit']}/{res['n_eval']} "
          f"(p0 {100*res['p0']:.0f}%), 이항 p {res['binom_p']:.3f}, 원형 이동 p {res['circ_p']:.3f}")
print("\n(2) 랠리 상승률 × 붕괴 하락률 (경보 기준 252일)")
for rise in (0.25, 0.30, 0.35):
    for drop in (0.10, 0.15, 0.20):
        ep = events(rise, drop)
        if len(ep) < 3:
            print(f"  {int(rise*100)}%/{int(drop*100)}%: 사건 {len(ep)}건 — 생략")
            continue
        res = run(ep, 252)
        out["thresholds"][f"{int(rise*100)}/{int(drop*100)}"] = res
        print(f"  {int(rise*100)}%/{int(drop*100)}%: 사건 {res['n_events']}건, 고점 전 V {res['up_pct']:+.0f}% "
              f"(p {res['p_pre']:.3f}), 적중 {res['n_hit']}/{res['n_eval']} (p0 {100*res['p0']:.0f}%), "
              f"이항 p {res['binom_p']:.3f}, 원형 이동 p {res['circ_p']:.3f}")
json.dump(out, open(RES / "sensitivity.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
