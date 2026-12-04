"""18단계: 경보를 'm거래일 연속'일 때만 인정하면 결과가 어떻게 되나.

보고서 경보 규칙 A(t) = 1{V(t) > Q_0.9(t)} (V = Var30[r], 직전 252일 90백분위)를 그대로 쓰고,
A_m(t) = 1 ⟺ A(t), A(t−1), ..., A(t−m+1) 이 모두 1  (m일째 연속되는 날부터 경보로 인정).
m = 1 이 보고서와 같다.
지표: 고점 전 60거래일 적중 수, 무작위 날짜 적중률 p0, 이항 p (보고서 방식),
      원형 이동 p (경보열을 통째로 무작위만큼 밀어서 적중 수를 다시 셈 — 경보가 몰려 나오는 성질과
      사건 간격을 그대로 두는 검정), 경보일 수, 경보 구간(연속 묶음) 수, 정밀도(경보일 중 고점 전 60일 안 비율).
결과: results/alarm_persistence.json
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
a, b = es["alarm_hit_windows"]["lead"]

V = rolling_var(op["r_causal_main"], 30)
A1 = alarms(V, L, Q, L).to_numpy()
x = V.to_numpy()
valid = np.where(~np.isnan(x))[0]
elig = np.arange(valid.min() - L0, valid.max() - L1 + 1)
idx = elig[:, None] + np.arange(L0, L1 + 1)[None, :]
elig = elig[~np.isnan(x[idx]).any(axis=1)]


def persist(A, m):
    out = A.copy()
    for j in range(1, m):
        prev = np.full_like(A, np.nan)
        prev[j:] = A[:-j]
        out = np.where(np.isnan(out) | np.isnan(prev), np.nan, out * prev)
    return out


def hit(al, c):
    if c + a < 0 or c + b >= len(al):
        return np.nan
    seg = al[c + a: c + b + 1]
    return np.nan if np.isnan(seg).any() else float(np.nansum(seg) > 0)


def episodes(al):
    v = np.nan_to_num(al)
    return int(np.sum((v[1:] == 1) & (v[:-1] == 0)) + (v[0] == 1))


near = np.zeros(len(dates), bool)
for c in ev_pos:
    near[max(c - 60, 0):c] = True
rng = np.random.default_rng(SEED)
ok_range = np.where(~np.isnan(A1))[0]
lo_, hi_ = ok_range.min(), ok_range.max() + 1
shifts = rng.integers(60, (hi_ - lo_) - 60, 5000)

res = {}
print(" m  적중   p0    이항p  원형이동p  경보일  구간수  정밀도(기준)")
for m in (1, 2, 3, 5, 10):
    al = persist(A1, m)
    eh = np.array([hit(al, c) for c in ev_pos])
    n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
    p0 = float(np.nanmean([hit(al, c) for c in elig]))
    bp = float(binom.sf(n_hit - 1, n_ok, p0))
    seg = al[lo_:hi_]
    sh_hits = []
    for k in shifts:
        als = np.full_like(al, np.nan)
        als[lo_:hi_] = np.roll(seg, k)
        sh_hits.append(np.nansum([hit(als, c) for c in ev_pos]))
    cp_ = float((np.sum(np.array(sh_hits) >= n_hit) + 1) / (len(shifts) + 1))
    n_al = int(np.nansum(al))
    prec = float(np.nansum(al[near]) / n_al) if n_al else np.nan
    base = float(near[~np.isnan(al)].mean())
    first = {}
    for e, c in zip(ev.index, ev_pos):
        s = al[c - 60:c]
        on = np.where(s == 1)[0]
        first[e] = None if np.isnan(s).any() else (int(60 - on[0]) if len(on) else 0)
    res[m] = dict(n_hit=n_hit, n_eval=n_ok, p0=p0, binom_p=bp, circular_shift_p=cp_, alarm_days=n_al,
                  episodes=episodes(al), precision=prec, base=base, first_alarm_days_before=first)
    print(f"{m:2d}  {n_hit}/{n_ok}  {100*p0:4.0f}%  {bp:.3f}   {cp_:.3f}     {n_al:4d}   {episodes(al):4d}   "
          f"{100*prec:.0f}% ({100*base:.0f}%)")
print("사건별 첫 경보(고점 며칠 전, 0=없음):")
for m in res:
    print(f"  m={m}:", res[m]["first_alarm_days_before"])
json.dump(res, open(RES / "alarm_persistence.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
