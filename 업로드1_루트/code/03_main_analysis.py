"""3단계: 랠리 붕괴 사건 탐지 + 사건 연구 + 경보 + 제목 판정 (config 규칙 그대로).

사용: python 03_main_analysis.py [lookback]   (lookback 기본 252; 강건성에서 125/500)
결과: results/events.csv, results/event_study_<tag>.json, results/alarms_<tag>.csv, figures/*.pdf|png
"""
import json
import sys

import numpy as np
import pandas as pd

from common import (C_BAND, C_BLUE, C_INK, C_INK2, C_ORANGE, FIG, RES, alarms, detect_events,
                    load_cfg, load_prices, setup_matplotlib)

cfg = load_cfg()
es = cfg["event_study"]
lookback = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["alarm"]["lookback_days"]
TAG = "" if lookback == cfg["alarm"]["lookback_days"] else f"_lb{lookback}"
rng = np.random.default_rng(cfg["meta"]["random_seed"])

px = load_prices(cfg)
sox = px[cfg["events"]["series"]]
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
dates = op.index
A0 = pd.Timestamp(cfg["data"]["analysis_start"])

# ---------------- 사건 ----------------
ev, status = detect_events(sox, cfg["events"]["rally_rise"], cfg["events"]["crash_drop"])
ev = ev[ev["peak_date"] >= A0].reset_index(drop=True)
ev.index = [f"E{k+1}" for k in range(len(ev))]
if not TAG:
    ev.to_csv(RES / "events.csv", index_label="event", date_format="%Y-%m-%d", float_format="%.4f")
    json.dump({k: (str(v.date()) if hasattr(v, "date") else v) for k, v in status.items()},
              open(RES / "events_status_at_end.json", "w"), indent=1)
print(ev[["trough_date", "peak_date", "crash_confirm_date", "rally_gain",
          "max_drawdown_until_next_rally"]])
print("status at data end:", status)

pos = {d: i for i, d in enumerate(dates)}
ev_pos = np.array([pos[d] for d in ev["peak_date"]])
K = len(ev_pos)
L0, L1 = es["window"]
lags = np.arange(L0, L1 + 1)


def window_matrix(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    idx = centers[:, None] + lags[None, :]
    ok = (idx >= 0) & (idx < len(x))
    out = np.full(idx.shape, np.nan)
    out[ok] = x[idx[ok]]
    return out


def seg_mean(M: np.ndarray, w) -> np.ndarray:
    a, b = w
    cols = (lags >= a) & (lags <= b)
    return np.nanmean(M[:, cols], axis=1)


def study(name: str, x: pd.Series) -> dict:
    x = x.reindex(dates).to_numpy(float)
    valid = np.where(~np.isnan(x))[0]
    lo, hi = valid.min(), valid.max()
    elig = np.arange(lo - L0, hi - L1 + 1)              # ±60 창이 완전히 유효 구간 안
    elig = elig[~np.isnan(window_matrix(x, elig)).any(axis=1)]
    Mev = window_matrix(x, ev_pos)
    Mel = window_matrix(x, elig)
    obs = {k: float(np.nanmean(seg_mean(Mev, es[k]))) for k in ("pre_window", "post_window", "rally_window")}
    segs = {k: seg_mean(Mel, es[k]) for k in obs}
    B = es["random_draws"]
    draws = np.array([rng.choice(len(elig), K, replace=False) for _ in range(B)])
    null = {k: segs[k][draws].mean(axis=1) for k in obs}
    pvals = {"pre_window": float((np.sum(null["pre_window"] >= obs["pre_window"]) + 1) / (B + 1)),
             "post_window": float((np.sum(null["post_window"] >= obs["post_window"]) + 1) / (B + 1)),
             "rally_window": float((np.sum(null["rally_window"] <= obs["rally_window"]) + 1) / (B + 1))}
    curve_null = np.stack([Mel[d].mean(axis=0) for d in draws])  # B × len(lags)
    band = np.nanpercentile(curve_null, [2.5, 50, 97.5], axis=0)
    mean_curve = np.nanmean(Mev, axis=0)
    above = lags[(mean_curve > band[2])]
    per_event = {e: {k: float(np.nanmean(Mev[j, (lags >= es[k][0]) & (lags <= es[k][1])]))
                     for k in obs} for j, e in enumerate(ev.index)}
    # 경보
    # 최소 이력 = 기준 기간 전체 (기본 252 = config min_history; 강건성 125/500도 창 전체를 요구)
    al = alarms(pd.Series(x, index=dates), lookback, cfg["alarm"]["quantile"], lookback)
    alv = al.to_numpy()
    hits = {}
    for wname, (a, b) in es["alarm_hit_windows"].items():
        def any_alarm(c):
            # 창 전체(a..b)가 판정 가능할 때만 평가 — 일부라도 경보 판정 불가일이 있으면 NaN
            if c + a < 0 or c + b >= len(alv):
                return np.nan
            seg = alv[c + a: c + b + 1]
            if np.isnan(seg).any():
                return np.nan
            return float(np.nansum(seg) > 0)
        ev_hit = [any_alarm(c) for c in ev_pos]
        base = np.array([any_alarm(c) for c in elig])
        p0 = float(np.nanmean(base))
        n_ok = int(np.sum(~np.isnan(ev_hit)))
        n_hit = int(np.nansum(ev_hit))
        from scipy.stats import binom
        hits[wname] = dict(per_event=dict(zip(ev.index, ev_hit)), n_evaluable=n_ok, n_hit=n_hit,
                           random_rate=p0, binom_p=float(binom.sf(n_hit - 1, n_ok, p0)) if n_ok else None)
    n_alarm = int(np.nansum(alv))
    near = np.zeros(len(alv), bool)
    for c in ev_pos:
        near[max(c - 60, 0): c] = True          # 사건 전 [-60, -1]
    precision = float(np.nansum(alv[near]) / n_alarm) if n_alarm else None
    return dict(index=name, lookback=lookback, K=K, n_eligible=int(len(elig)), observed=obs, p_values=pvals,
                null_mean={k: float(v.mean()) for k, v in null.items()},
                null_q975={k: float(np.quantile(v, .975)) for k, v in null.items()},
                lags_mean_above_null975=above.tolist(), per_event=per_event, alarm_hits=hits,
                n_alarm_days=n_alarm, frac_alarm_days_within_60d_before_event=precision,
                frac_days_within_60d_before_event=float(near[~np.isnan(alv)].mean()),
                _curve=mean_curve, _band=band, _Mev=Mev, _alarms=al)


studies = {}
for name in ["r_causal_main", "var60_causal_main", "r_causal_aux", "var60_causal_aux",
             "r_zero_main", "r_zero_aux"]:
    studies[name] = study(name, op[name])

# ---------------- 제목 판정 (메인 지수 r, main 대역, 인과 위상) ----------------
m = studies["r_causal_main"]["p_values"]
a = es["alpha"]
if m["pre_window"] < a:
    verdict = "lead"
elif m["post_window"] < a:
    verdict = "concurrent"
else:
    verdict = "null"
decision = dict(verdict=verdict, rule=es["decision"], p_pre=m["pre_window"], p_post=m["post_window"],
                title_word={"lead": "예측", "concurrent": "탐지", "null": "(저자와 협의)"}[verdict])
print("DECISION:", decision)

clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in studies.items()}
json.dump(dict(decision=decision, events=list(ev.index), studies=clean),
          open(RES / f"event_study{TAG}.json", "w", encoding="utf8"), indent=1, ensure_ascii=False, default=str)
pd.DataFrame({k: v["_alarms"] for k, v in studies.items()}).to_csv(RES / f"alarms{TAG}.csv")
for k, v in clean.items():
    print(f"{k:20s} obs={ {kk: round(vv, 4) for kk, vv in v['observed'].items()} } p={ {kk: round(vv, 4) for kk, vv in v['p_values'].items()} }")
    print(f"{'':20s} alarm hits:", {w: (h['n_hit'], h['n_evaluable'], round(h['random_rate'], 3), round(h['binom_p'], 3) if h['binom_p'] is not None else None) for w, h in v['alarm_hits'].items()})

if TAG:
    sys.exit()

# ---------------- 그림 ----------------
plt = setup_matplotlib()
import matplotlib.dates as mdates


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# 그림 1: 전체 개관
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.2]))
s = sox.loc[A0:]
ax[0].plot(s.index, s, color=C_INK, lw=1.0)
ax[0].set_yscale("log")
ax[0].set_ylabel("^SOX (로그 눈금)")
for e, row in ev.iterrows():
    ax[0].axvspan(row["trough_date"] if row["trough_date"] >= A0 else A0, row["peak_date"], color=C_BAND, alpha=.45, lw=0)
    for k in range(2):
        ax[k].axvline(row["peak_date"], color=C_ORANGE, lw=1.0, ls="--")
    ax[0].annotate(e, (row["peak_date"], row["peak_px"]), xytext=(2, 4), textcoords="offset points",
                   fontsize=8, color=C_INK2)
rz = op["r_zero_main"].loc[A0:]
rc = op["r_causal_main"].loc[A0:]
ax[1].plot(rc.index, rc.rolling(20).mean(), color=C_BLUE, lw=1.4, label="인과 r(t), 20일 이동평균")
ax[1].plot(rz.index, rz.rolling(20).mean(), color=C_INK2, lw=1.0, ls=":", label="영위상 r(t), 20일 이동평균 (그림용)")
ax[1].set_ylabel("오더 파라미터 r")
ax[1].legend(loc="lower left", fontsize=8, ncol=2)
ax[1].xaxis.set_major_locator(mdates.YearLocator())
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.align_ylabels()
save(fig, "fig1_overview")

# 그림 2: 사건 정렬 평균 (r, var60) vs 무작위 날짜
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for axx, name, lab in [(axs[0], "r_causal_main", "평균 r (인과, 5–20일 대역)"),
                       (axs[1], "var60_causal_main", "평균 60일 분산 Var$_{60}$[r]")]:
    st = studies[name]
    axx.fill_between(lags, st["_band"][0], st["_band"][2], color=C_BAND, alpha=.7, lw=0, label="무작위 날짜 95% 구간")
    axx.plot(lags, st["_band"][1], color=C_INK2, lw=1.0, ls=":", label="무작위 날짜 중앙값")
    axx.plot(lags, st["_curve"], color=C_BLUE, lw=1.8, label=f"사건 평균 (n={K})")
    axx.axvline(0, color=C_ORANGE, lw=1.0, ls="--")
    axx.axvspan(*es["pre_window"], color=C_ORANGE, alpha=.08, lw=0)
    axx.set_xlabel("사건일(SOX 고점) 기준 거래일")
    axx.set_title(lab)
axs[0].legend(loc="lower left", fontsize=7)
fig.tight_layout()
save(fig, "fig2_event_average")

# 그림 3: 사건별 (SOX 정규화 / r) — 모든 사건
ncol = 3
nrow = int(np.ceil(K / ncol))
fig = plt.figure(figsize=(7.2, 2.35 * nrow))
gs = fig.add_gridspec(2 * nrow, ncol, height_ratios=[1, 1.7] * nrow, hspace=0.25, wspace=0.18)
Mr = studies["r_causal_main"]["_Mev"]
Mz = studies["r_zero_main"]["_Mev"]
for j, (e, row) in enumerate(ev.iterrows()):
    rr, cc = divmod(j, ncol)
    a0 = fig.add_subplot(gs[2 * rr, cc])
    a1 = fig.add_subplot(gs[2 * rr + 1, cc], sharex=a0)
    c = ev_pos[j]
    idx = np.clip(c + lags, 0, len(dates) - 1)
    sv = sox.reindex(dates).to_numpy()[idx] / row["peak_px"]
    sv[(c + lags < 0) | (c + lags >= len(dates))] = np.nan
    a0.plot(lags, sv, color=C_INK, lw=1.0)
    a0.set_ylim(0.5, 1.45)
    a0.set_title(f"{e}  고점 {row['peak_date']:%Y-%m-%d}", fontsize=8.5, loc="left")
    a1.plot(lags, pd.Series(Mr[j]).rolling(5, min_periods=1).mean(), color=C_BLUE, lw=1.3)
    a1.plot(lags, pd.Series(Mz[j]).rolling(5, min_periods=1).mean(), color=C_INK2, lw=0.9, ls=":")
    a1.set_ylim(0.15, 1.02)
    for axx in (a0, a1):
        axx.axvline(0, color=C_ORANGE, lw=.9, ls="--")
    a1.set_xticks([-60, -20, 0, 20, 60])
    plt.setp(a0.get_xticklabels(), visible=False)
    if rr < nrow - 1:
        plt.setp(a1.get_xticklabels(), visible=False)
    if cc:
        plt.setp(a0.get_yticklabels(), visible=False)
        plt.setp(a1.get_yticklabels(), visible=False)
    else:
        a0.set_ylabel("SOX/고점", fontsize=8)
        a1.set_ylabel("r (5일 평균)", fontsize=8)
fig.text(0.5, 0.06 / nrow, "사건일 기준 거래일   (실선: 인과 r,  점선: 영위상 r,  위 칸: SOX를 고점으로 나눈 값)",
         ha="center", fontsize=8.5)
save(fig, "fig3_events_each")

# 그림 4: 경보 타임라인
fig, ax = plt.subplots(figsize=(7.2, 1.9))
for k, (name, lab) in enumerate([("r_causal_main", "r 경보"), ("var60_causal_main", "Var$_{60}$ 경보")]):
    al = studies[name]["_alarms"]
    d_on = al.index[al == 1]
    ax.scatter(d_on, np.full(len(d_on), k), marker="|", s=60, color=[C_BLUE, C_ORANGE][k], lw=0.8)
for e, row in ev.iterrows():
    ax.axvline(row["peak_date"], color=C_INK, lw=.9, ls="--")
    ax.text(row["peak_date"], 1.6, e, fontsize=7.5, ha="center", color=C_INK2,
            bbox=dict(fc="white", ec="none", pad=0.5))
ax.set_yticks([0, 1], ["r 경보", "Var$_{60}$ 경보"])
ax.set_ylim(-.6, 1.8)
ax.grid(axis="y", visible=False)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "fig4_alarms")
print("figures saved")
