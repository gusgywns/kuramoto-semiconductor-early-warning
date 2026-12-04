"""20단계: 경보 적중 판정 창 길이를 바꾸면 (고점 전 W거래일 안에 경보가 하루라도 있으면 적중).

경보 규칙은 보고서 그대로: V = Var30[r], A(t) = 1{V(t) > 직전 252일 90백분위}.
W = 10, 20, 30, 40, 60(보고서).
지표: 적중 / 평가 수, 무작위 날짜 적중률 p0, 이항 p, 원형 이동 p(5,000회),
      정밀도(경보일 중 어떤 고점의 직전 W일 안에 있는 비율)와 무작위 기준, 사건별 고점 전 경보 날짜(k).
결과: results/hit_window.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binom

from common import RES, alarms, load_cfg, rolling_var

cfg = load_cfg()
L = cfg["alarm"]["lookback_days"]
Q = cfg["alarm"]["quantile"]
es = cfg["event_study"]
SEED = cfg["meta"]["random_seed"]
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date"]).set_index("event")
dates = op.index
pos = {d: i for i, d in enumerate(dates)}
ev_pos = np.array([pos[d] for d in ev["peak_date"]])
L0, L1 = es["window"]

V = rolling_var(op["r_causal_main"], 30)
al = alarms(V, L, Q, L).to_numpy()
x = V.to_numpy()
valid = np.where(~np.isnan(x))[0]
elig = np.arange(valid.min() - L0, valid.max() - L1 + 1)
idx = elig[:, None] + np.arange(L0, L1 + 1)[None, :]
elig = elig[~np.isnan(x[idx]).any(axis=1)]

okr = np.where(~np.isnan(al))[0]
lo, hi = okr.min(), okr.max() + 1
rng = np.random.default_rng(SEED)
shifts = rng.integers(60, (hi - lo) - 60, 5000)

# 사건별 고점 전 60일 안 경보 날짜 (k = 고점 기준 거래일)
alarm_days = {}
for e, c in zip(ev.index, ev_pos):
    s = al[c - 60:c]
    alarm_days[e] = None if np.isnan(s).any() else [int(k - 60) for k in np.where(s == 1)[0]]
print("사건별 고점 전 60거래일 안 경보일 (k):")
for e, v in alarm_days.items():
    print(f"  {e}: {v}")

out = dict(alarm_days_k=alarm_days, windows={})
print("\n  W   적중    p0     이항p   원형이동p   정밀도(무작위 기준)")
for W in (10, 20, 30, 40, 60):
    def hit(arr, c):
        if c - W < 0 or c - 1 >= len(arr):
            return np.nan
        s = arr[c - W:c]
        return np.nan if np.isnan(s).any() else float(np.nansum(s) > 0)

    eh = np.array([hit(al, c) for c in ev_pos])
    n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
    p0 = float(np.nanmean([hit(al, c) for c in elig]))
    bp = float(binom.sf(n_hit - 1, n_ok, p0))
    seg = al[lo:hi]
    sh = []
    for k in shifts:
        als = np.full_like(al, np.nan); als[lo:hi] = np.roll(seg, k)
        sh.append(np.nansum([hit(als, c) for c in ev_pos]))
    cp_ = float((np.sum(np.array(sh) >= n_hit) + 1) / (len(sh) + 1))
    near = np.zeros(len(dates), bool)
    for c in ev_pos:
        near[max(c - W, 0):c] = True
    n_al = int(np.nansum(al))
    prec = float(np.nansum(al[near]) / n_al)
    base = float(near[~np.isnan(al)].mean())
    out["windows"][W] = dict(n_hit=n_hit, n_eval=n_ok, p0=p0, binom_p=bp, circular_shift_p=cp_,
                             precision=prec, base=base, lift=prec / base)
    print(f" {W:3d}  {n_hit}/{n_ok}  {100*p0:4.0f}%   {bp:.3f}    {cp_:.3f}     {100*prec:.0f}% ({100*base:.0f}%)")
json.dump(out, open(RES / "hit_window.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
