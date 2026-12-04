"""7단계: 비교 지표 Var60[r] 상세 보기 (사전 지정 지표, 규칙은 config 그대로).

- 사건별: 붕괴 전 60일 안 첫 경보까지 남은 거래일, 고점 당일 Var60의 직전 1년 백분위
- 경보일 중 '사건 전 60일' 비율(정밀도) vs 전체 날 중 그 비율(기준)
결과: results/var60_detail.json, results/var60_per_event.csv, figures/fig6_var60.*
"""
import json

import numpy as np
import pandas as pd

from common import (C_BAND, C_BLUE, C_INK, C_INK2, C_ORANGE, FIG, RES, load_cfg, load_prices,
                    setup_matplotlib)

cfg = load_cfg()
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
al = pd.read_csv(RES / "alarms.csv", index_col=0, parse_dates=True)
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date", "crash_confirm_date", "trough_date"])
es = json.load(open(RES / "event_study.json", encoding="utf8"))
sox = load_prices(cfg)["^SOX"]
dates = op.index
pos = {d: i for i, d in enumerate(dates)}
L = cfg["alarm"]["lookback_days"]

rows = []
for _, e in ev.iterrows():
    out = {"event": e["event"], "peak_date": e["peak_date"].date()}
    for name in ("var60_causal_main", "r_causal_main"):
        x = op[name]
        a = al[name]
        c = pos[e["peak_date"]]
        hist = x.iloc[max(c - L, 0):c].dropna()
        out[f"{name}_pct_at_peak"] = float((hist < x.iloc[c]).mean() * 100) if len(hist) >= L else np.nan
        pre = a.iloc[c - 60:c]
        on = np.where(pre.to_numpy() == 1)[0]
        out[f"{name}_first_alarm_days_before"] = int(60 - on[0]) if len(on) else None
        out[f"{name}_alarm_days_in_pre60"] = int(np.nansum(pre)) if pre.notna().all() else None
        cc = pos[e["crash_confirm_date"]]
        out[f"{name}_alarm_peak_to_confirm"] = int(np.nansum(a.iloc[c:cc + 1]))
    out["days_peak_to_confirm"] = pos[e["crash_confirm_date"]] - pos[e["peak_date"]]
    rows.append(out)
per = pd.DataFrame(rows)
per.to_csv(RES / "var60_per_event.csv", index=False)

v = es["studies"]["var60_causal_main"]
summary = dict(
    observed=v["observed"], null_mean=v["null_mean"], p_values=v["p_values"],
    alarm_hits=v["alarm_hits"], n_alarm_days=v["n_alarm_days"],
    precision_alarm_days_in_pre60=v["frac_alarm_days_within_60d_before_event"],
    base_rate_days_in_pre60=v["frac_days_within_60d_before_event"],
    lift=v["frac_alarm_days_within_60d_before_event"] / v["frac_days_within_60d_before_event"],
    lags_mean_above_null975=v["lags_mean_above_null975"],
    note="사전 지정 비교 지표. 제목 판정에는 쓰지 않음(config event_study.decision).",
)
# 탐색적(사전 지정 아님): 경보열을 원형으로 밀어(circular shift) 경보의 뭉침 구조를 유지한 귀무분포에서
# '경보일 중 사건 전 [-60,-1] 비율'이 관측값 이상일 확률
rng = np.random.default_rng(cfg["meta"]["random_seed"])
for name in ("var60_causal_main", "r_causal_main"):
    s = al[name].dropna()
    idx = np.array([dates.get_loc(d) for d in s.index])
    near = np.zeros(len(dates), bool)
    for d in ev["peak_date"]:
        c = pos[d]
        near[max(c - 60, 0):c] = True
    nv = near[idx]
    av = s.to_numpy().astype(bool)
    obs = nv[av].mean()
    sh = np.array([nv[np.roll(av, k)].mean() for k in rng.integers(60, len(av) - 60, 5000)])
    summary[f"exploratory_circular_shift_{name}"] = dict(
        observed=float(obs), null_mean=float(sh.mean()), p=float((np.sum(sh >= obs) + 1) / (len(sh) + 1)))
print({k: v for k, v in summary.items() if k.startswith("exploratory")})
json.dump(summary, open(RES / "var60_detail.json", "w", encoding="utf8"), indent=1, ensure_ascii=False, default=str)
print(per.to_string())
print({k: summary[k] for k in ("p_values", "precision_alarm_days_in_pre60", "base_rate_days_in_pre60", "lift")})

# ---------------- 그림 6 ----------------
plt = setup_matplotlib()
import matplotlib.dates as mdates

A0 = pd.Timestamp(cfg["data"]["analysis_start"])
x = op["var60_causal_main"].loc[A0:]
thr = op["var60_causal_main"].shift(1).rolling(L, min_periods=L).quantile(cfg["alarm"]["quantile"]).loc[A0:]
a = al["var60_causal_main"].loc[A0:]
fig, axs3 = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True,
                         gridspec_kw=dict(height_ratios=[0.9, 0.9, 1.3], hspace=0.42))
ax = [axs3[0], axs3[2]]
s = sox.loc[A0:]
ax[0].plot(s.index, s, color=C_INK, lw=1.0)
ax[0].set_yscale("log")
ax[0].set_ylabel("^SOX (로그)")
rc = op["r_causal_main"].loc[A0:].rolling(20).mean()
rz = op["r_zero_main"].loc[A0:].rolling(20).mean()
axs3[1].plot(rc.index, rc, color=C_BLUE, lw=1.2, label="인과 $r$")
axs3[1].plot(rz.index, rz, color=C_INK2, lw=0.8, ls=":", label="영위상 $r$ (그림 전용)")
axs3[1].set_ylabel("$r$ (20일 평균)")
axs3[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, ncol=2, borderaxespad=0.2)
for _, e in ev.iterrows():
    axs3[1].axvline(e["peak_date"], color=C_ORANGE, lw=0.9, ls="--")
ax[1].plot(x.index, x, color=C_BLUE, lw=1.3, label=r"$\mathrm{Var}_{60}[r]$ (인과)")
ax[1].plot(thr.index, thr, color=C_INK2, lw=0.9, ls=":", label="경보 기준선 (직전 1년 90백분위)")
on = a.index[a == 1]
ax[1].scatter(on, np.full(len(on), x.max() * 1.04), marker="|", s=40, color=C_ORANGE, lw=0.8, label="경보일")
for _, e in ev.iterrows():
    ax[0].axvspan(e["peak_date"], e["crash_confirm_date"], color=C_ORANGE, alpha=.18, lw=0)
    ax[1].axvspan(e["peak_date"], e["crash_confirm_date"], color=C_ORANGE, alpha=.18, lw=0)
    for k in range(2):
        ax[k].axvline(e["peak_date"], color=C_ORANGE, lw=0.9, ls="--")
    ax[0].annotate(e["event"], (e["peak_date"], e["peak_px"]), xytext=(2, 4), textcoords="offset points",
                   fontsize=7.5, color=C_INK2)
ax[1].set_ylabel(r"$\mathrm{Var}_{60}[r]$")
ax[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, ncol=3, borderaxespad=0.2)
ax[1].set_ylim(top=x.max() * 1.09)
ax[1].xaxis.set_major_locator(mdates.YearLocator())
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.align_ylabels()
fig.savefig(FIG / "fig6_var60.pdf")
fig.savefig(FIG / "fig6_var60.png")
plt.close(fig)
print("saved fig6")

# ---------------- 그림 7: 사건별 Var60 (모든 사건) ----------------
lags = np.arange(-60, 61)
xv = op["var60_causal_main"].to_numpy()
thv = op["var60_causal_main"].shift(1).rolling(L, min_periods=L).quantile(cfg["alarm"]["quantile"]).to_numpy()
K = len(ev)
ncol = 3
nrow = int(np.ceil(K / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.75 * nrow), sharex=True, sharey=True)
for j, (_, e) in enumerate(ev.iterrows()):
    a_ = axs.flat[j]
    c = pos[e["peak_date"]]
    idx = c + lags
    okk = (idx >= 0) & (idx < len(xv))
    yy = np.full(len(lags), np.nan)
    tt = np.full(len(lags), np.nan)
    yy[okk], tt[okk] = xv[idx[okk]], thv[idx[okk]]
    a_.plot(lags, yy, color=C_BLUE, lw=1.3)
    a_.plot(lags, tt, color=C_INK2, lw=0.9, ls=":")
    a_.fill_between(lags, yy, tt, where=yy > tt, color=C_ORANGE, alpha=.35, lw=0)
    a_.axvline(0, color=C_ORANGE, lw=.9, ls="--")
    cc_ = pos[e["crash_confirm_date"]] - c
    if cc_ <= 60:
        a_.axvline(cc_, color=C_INK2, lw=.8, ls="-.")
    a_.set_title(f"{e['event']}  고점 {e['peak_date']:%Y-%m-%d}", fontsize=8.5, loc="left")
    a_.set_xticks([-60, -20, 0, 20, 60])
for a_ in axs.flat[K:]:
    a_.set_visible(False)
for r_ in range(nrow):
    axs[r_, 0].set_ylabel(r"$\mathrm{Var}_{60}[r]$", fontsize=8)
fig.text(0.5, -0.01, "사건일(고점) 기준 거래일   (실선: Var$_{60}[r]$, 점선: 경보 기준선, 주황: 경보 구간, "
         "일점쇄선: -15% 붕괴 확인일)", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig7_var60_events.pdf")
fig.savefig(FIG / "fig7_var60_events.png")
print("saved fig7")
