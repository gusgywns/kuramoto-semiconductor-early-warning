"""9단계 (탐색적, 결과 확인 후 추가): r 분산의 창 길이를 바꿔 본다.

Var_w[r] (w = 10, 20, 30, 40, 60거래일)에 대해 03_main_analysis.py와 똑같은 사건 연구·경보 분석을 한다.
- 사건, 무작위 날짜 5,000묶음, 단측 p, 경보 규칙(직전 252일 90백분위)은 config 그대로.
- 난수는 03과 같은 순서로 쓴다(시드 → r 사건연구 → 분산 사건연구). 그래서 w=60은 기존 결과와 같아야 한다.
- 기존 결과 파일은 건드리지 않는다. 결과: results/explore_var_window.json, figures/explore_var_window.png
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binom

from common import (C_BAND, C_BLUE, C_INK2, C_ORANGE, FIG, RES, alarms, load_cfg, rolling_var,
                    setup_matplotlib)

cfg = load_cfg()
es = cfg["event_study"]
L = cfg["alarm"]["lookback_days"]
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date"]).set_index("event")
dates = op.index
pos = {d: i for i, d in enumerate(dates)}
ev_pos = np.array([pos[d] for d in ev["peak_date"]])
K = len(ev_pos)
L0, L1 = es["window"]
lags = np.arange(L0, L1 + 1)


def window_matrix(x, centers):
    idx = centers[:, None] + lags[None, :]
    ok = (idx >= 0) & (idx < len(x))
    out = np.full(idx.shape, np.nan)
    out[ok] = x[idx[ok]]
    return out


def seg_mean(M, w):
    cols = (lags >= w[0]) & (lags <= w[1])
    return np.nanmean(M[:, cols], axis=1)


def study(x, rng):
    """03_main_analysis.study 와 같은 계산."""
    x = x.reindex(dates).to_numpy(float)
    valid = np.where(~np.isnan(x))[0]
    lo, hi = valid.min(), valid.max()
    elig = np.arange(lo - L0, hi - L1 + 1)
    elig = elig[~np.isnan(window_matrix(x, elig)).any(axis=1)]
    Mev, Mel = window_matrix(x, ev_pos), window_matrix(x, elig)
    keys = ("pre_window", "post_window", "rally_window")
    obs = {k: float(np.nanmean(seg_mean(Mev, es[k]))) for k in keys}
    segs = {k: seg_mean(Mel, es[k]) for k in keys}
    B = es["random_draws"]
    draws = np.array([rng.choice(len(elig), K, replace=False) for _ in range(B)])
    null = {k: segs[k][draws].mean(axis=1) for k in keys}
    pv = {"pre_window": float((np.sum(null["pre_window"] >= obs["pre_window"]) + 1) / (B + 1)),
          "post_window": float((np.sum(null["post_window"] >= obs["post_window"]) + 1) / (B + 1)),
          "rally_window": float((np.sum(null["rally_window"] <= obs["rally_window"]) + 1) / (B + 1))}
    curve_null = np.stack([Mel[d].mean(axis=0) for d in draws])
    band = np.nanpercentile(curve_null, [2.5, 50, 97.5], axis=0)
    per_pre = {e: float(np.nanmean(Mev[j, (lags >= -20) & (lags <= -1)])) for j, e in enumerate(ev.index)}
    al = alarms(pd.Series(x, index=dates), L, cfg["alarm"]["quantile"], L)
    alv = al.to_numpy()

    def any_alarm(c, a, b):
        if c + a < 0 or c + b >= len(alv):
            return np.nan
        seg = alv[c + a: c + b + 1]
        return np.nan if np.isnan(seg).any() else float(np.nansum(seg) > 0)

    hits = {}
    for wname, (a, b) in es["alarm_hit_windows"].items():
        eh = [any_alarm(c, a, b) for c in ev_pos]
        p0 = float(np.nanmean([any_alarm(c, a, b) for c in elig]))
        n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
        first = {}
        if wname == "lead":
            for j, c in enumerate(ev_pos):
                seg = alv[c - 60:c]
                on = np.where(seg == 1)[0]
                first[ev.index[j]] = None if np.isnan(eh[j]) else (int(60 - on[0]) if len(on) else 0)
        hits[wname] = dict(n_hit=n_hit, n_evaluable=n_ok, random_rate=p0,
                           binom_p=float(binom.sf(n_hit - 1, n_ok, p0)), first_alarm_days_before=first)
    near = np.zeros(len(alv), bool)
    for c in ev_pos:
        near[max(c - 60, 0):c] = True
    n_alarm = int(np.nansum(alv))
    prec = float(np.nansum(alv[near]) / n_alarm)
    base = float(near[~np.isnan(alv)].mean())
    # 탐색적: 경보열 원형 이동 검정 (07과 같은 방식, 별도 시드)
    rs = np.random.default_rng(cfg["meta"]["random_seed"])
    s = al.dropna()
    idx = np.array([dates.get_loc(d) for d in s.index])
    nv, av = near[idx], s.to_numpy().astype(bool)
    sh = np.array([nv[np.roll(av, k)].mean() for k in rs.integers(60, len(av) - 60, 5000)])
    pre_ex = np.mean([v for e, v in per_pre.items() if e != "E3"])
    return dict(observed=obs, null_mean={k: float(v.mean()) for k, v in null.items()}, p_values=pv,
                up_pct=100 * (obs["pre_window"] / null["pre_window"].mean() - 1),
                up_pct_without_E3=100 * (pre_ex / null["pre_window"].mean() - 1),
                per_event_pre=per_pre, alarm_hits=hits, n_alarm_days=n_alarm,
                precision=prec, base=base, lift=prec / base,
                circular_shift_p=float((np.sum(sh >= prec) + 1) / (len(sh) + 1)),
                _curve=np.nanmean(Mev, axis=0), _band=band)


out = {}
for band_name in ("main", "aux"):
    r = op[f"r_causal_{band_name}"]
    for w in ((10, 20, 30, 40, 60) if band_name == "main" else (20, 60)):
        rng = np.random.default_rng(cfg["meta"]["random_seed"])
        study(r, rng)                               # 03과 같은 난수 순서를 위해 r 사건연구를 먼저 소비
        out[f"var{w}_{band_name}"] = study(rolling_var(r, w), rng)

clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in out.items()}
json.dump(dict(note="탐색적 분석(결과 확인 후 추가). 사전 판정 규칙에는 쓰지 않음.", results=clean),
          open(RES / "explore_var_window.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

# 재현 확인: w=60 main 이 기존 event_study.json 과 같은가
old = json.load(open(RES / "event_study.json", encoding="utf8"))["studies"]["var60_causal_main"]
same = (abs(old["p_values"]["pre_window"] - clean["var60_main"]["p_values"]["pre_window"]) < 1e-12 and
        abs(old["observed"]["pre_window"] - clean["var60_main"]["observed"]["pre_window"]) < 1e-12)
print("REPRODUCES existing var60 result:", same)

hdr = f"{'index':12s} {'pre/null':>15s} {'up%':>5s} {'p_pre':>6s} {'p_post':>6s} {'noE3%':>6s} {'hits':>6s} {'rand':>5s} {'p_hit':>6s} {'prec':>5s} {'base':>5s} {'lift':>5s} {'p_shift':>7s}"
print(hdr)
for k, v in clean.items():
    h = v["alarm_hits"]["lead"]
    print(f"{k:12s} {v['observed']['pre_window']:.4f}/{v['null_mean']['pre_window']:.4f} {v['up_pct']:5.0f} "
          f"{v['p_values']['pre_window']:6.3f} {v['p_values']['post_window']:6.3f} {v['up_pct_without_E3']:6.0f} "
          f"{h['n_hit']:>2d}/{h['n_evaluable']:<2d}  {100*h['random_rate']:4.0f}% {h['binom_p']:6.3f} "
          f"{100*v['precision']:4.0f}% {100*v['base']:4.0f}% {v['lift']:5.2f} {v['circular_shift_p']:7.3f}")
for k in ("var20_main", "var30_main", "var60_main"):
    print(k, "first alarm days before peak:", clean[k]["alarm_hits"]["lead"]["first_alarm_days_before"])

# 그림: 창 길이별 사건 평균 곡선 vs 무작위 구간
plt = setup_matplotlib()
fig, axs = plt.subplots(1, 5, figsize=(12, 2.5))
for ax, w in zip(axs, (10, 20, 30, 40, 60)):
    st = out[f"var{w}_main"]
    ax.fill_between(lags, st["_band"][0], st["_band"][2], color=C_BAND, alpha=.7, lw=0)
    ax.plot(lags, st["_band"][1], color=C_INK2, lw=0.9, ls=":")
    ax.plot(lags, st["_curve"], color=C_BLUE, lw=1.6)
    ax.axvline(0, color=C_ORANGE, lw=0.9, ls="--")
    ax.axvspan(-20, -1, color=C_ORANGE, alpha=.08, lw=0)
    ax.set_title(f"Var$_{{{w}}}[r]$  붕괴 전 p={clean[f'var{w}_main']['p_values']['pre_window']:.3f}", fontsize=8.5)
    ax.set_xticks([-60, -20, 0, 20, 60])
axs[0].set_ylabel("사건 평균 (파랑) / 무작위 95% (회색)", fontsize=7.5)
fig.text(0.5, -0.02, "사건일(고점) 기준 거래일  —  탐색적 분석", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "explore_var_window.png")
print("saved figure")
