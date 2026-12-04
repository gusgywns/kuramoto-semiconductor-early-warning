"""16단계: 고점 전 동기화 붕괴의 원인 — 연결 약화 / 허브 진폭 약화 / 개별 소음 증가 중 무엇인가.

모형: x_i = β_i·x_SOX + e_i  (5~20일 대역). 위상이 허브(SOX)에 묶이려면 β_i·A_SOX 가 A_e,i 보다 커야 한다.
매일(미래 정보 없이) 계산하는 지표 (30개 종목 G 평균):
  ① 연결   conn(t)  = 직전 30거래일 동안 종목 대역 신호와 SOX 대역 신호의 상관 (단기 연결 강도)
            beta(t)  = 직전 250거래일 수익률 회귀 β (장기 연결 강도)
  ② 허브   hub(t)   = SOX 대역 진폭 A_SOX(t)
  ③ 소음   idio(t)  = SOX 성분을 뺀 수익률의 대역 진폭 A_e,i(t)
  비율     snr(t)   = β_i·A_SOX / A_e,i
분석
  (a) 보고서와 같은 사건 연구: 고점 전 20거래일 평균이 무작위 날짜보다 낮은가/높은가
  (b) 사건마다 고점 전 40거래일 중 r이 가장 낮았던 날, 세 지표가 전체 기간 분포의 몇 백분위였나
  (c) r을 각 지표 하나만으로 회귀해 만든 r̂ 의 V = Var30[r̂] 가 고점 전 V 증가를 재현하는가
결과: results/mechanism.json, figures/mechanism.png/pdf
"""
import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from common import (C_AQUA, C_BLUE, C_INK, C_INK2, C_ORANGE, C_VIOLET, FIG, RES, _analytic_kernel, _warmup_mask,
                    bandpass_sos, load_cfg, load_prices, log_returns, rolling_var, setup_matplotlib)

cfg = load_cfg()
G = cfg["data"]["G"]
pc = cfg["phase"]
es = cfg["event_study"]
B = es["random_draws"]
SEED = cfg["meta"]["random_seed"]
sos = bandpass_sos(pc["bands_days"]["main"], pc["filter"]["order"])
Wc = pc["causal"]["window"]

px = load_prices(cfg)
ret = log_returns(px)
dates = ret.index
sox = ret["^SOX"]


def analytic_causal(x):
    """보고서 위상과 같은 인과 해석신호 z(t) (각도 = θ, 크기 = 진폭)."""
    out = np.full(len(x), np.nan + 0j)
    win = sliding_window_view(x, Wc)
    bad = np.isnan(win).any(axis=1)
    w = np.where(np.isnan(win), 0.0, win)
    w = w - w.mean(axis=1, keepdims=True)
    z = np.fft.ifft(np.fft.fft(w, axis=1) * _analytic_kernel(Wc), axis=1)
    v = signal.sosfilt(sos, z, axis=1)[:, -1]
    v[bad] = np.nan
    out[Wc - 1:] = v
    out[~_warmup_mask(x, pc["warmup_valid_returns"])] = np.nan
    return out


beta = ret[G].rolling(250, min_periods=200).cov(sox).div(sox.rolling(250, min_periods=200).var(), axis=0).shift(1)
resid = ret[G] - beta.mul(sox, axis=0)

Z = pd.DataFrame({c: analytic_causal(ret[c].to_numpy(float)) for c in G}, index=dates)
Ze = pd.DataFrame({c: analytic_causal(resid[c].to_numpy(float)) for c in G}, index=dates)
zs = pd.Series(analytic_causal(sox.to_numpy(float)), index=dates)

op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
r = op["r_causal_main"].reindex(dates)
r_chk = pd.Series(np.abs(np.nanmean(np.exp(1j * np.angle(Z.to_numpy())), axis=1)), index=dates)
print("r 재현 최대 차이:", float((r_chk - r).abs().max()))

xs = np.real(zs)
conn_i = pd.DataFrame({c: pd.Series(np.real(Z[c])).rolling(30, min_periods=30).corr(pd.Series(xs)).to_numpy()
                       for c in G}, index=dates)
A_sox = pd.Series(np.abs(zs), index=dates)
A_e = np.abs(Ze)
snr_i = beta.abs().mul(A_sox, axis=0) / A_e

ind = pd.DataFrame({
    "conn": conn_i.mean(axis=1),                  # ① 단기 연결
    "beta": beta.mean(axis=1),                    # ① 장기 연결
    "hub": np.log(A_sox),                         # ② 허브 진폭 (로그)
    "idio": np.log(A_e).mean(axis=1),             # ③ 개별 소음 (로그 평균)
    "snr": np.log(snr_i).mean(axis=1),            # 비율 (로그 평균)
    "r": r,
})
start = pd.Timestamp(cfg["data"]["analysis_start"])
ok_all = ind.loc[start:].dropna()
print("유효 기간:", ok_all.index[0].date(), "~", ok_all.index[-1].date(), f"({len(ok_all)}일)")

# ---------------- (a) 사건 연구 ----------------
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date"]).set_index("event")
pos = {d: i for i, d in enumerate(dates)}
ev_pos = np.array([pos[d] for d in ev["peak_date"]])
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
    with np.errstate(all="ignore"):
        return np.nanmean(M[:, cols], axis=1)


def study(x, wins):
    """wins: {이름: (a, b)}. 반환: 관측 평균, 무작위 평균, 낮은 쪽 p, 높은 쪽 p, 고점 정렬 곡선."""
    x = np.asarray(x, float).copy()
    x[dates < start] = np.nan
    valid = np.where(~np.isnan(x))[0]
    elig = np.arange(valid.min() - L0, valid.max() - L1 + 1)
    elig = elig[~np.isnan(window_matrix(x, elig)).any(axis=1)]
    rng = np.random.default_rng(SEED)
    draws = np.array([rng.choice(len(elig), len(ev_pos), replace=False) for _ in range(B)])
    Mev, Mel = window_matrix(x, ev_pos), window_matrix(x, elig)
    out = {}
    sd = np.nanstd(x)
    for nm, w in wins.items():
        obs = float(np.nanmean(seg_mean(Mev, w)))
        null = seg_mean(Mel, w)[draws].mean(axis=1)
        out[nm] = dict(obs=obs, null=float(null.mean()), diff_sd=float((obs - null.mean()) / sd),
                       p_low=float((np.sum(null <= obs) + 1) / (B + 1)),
                       p_high=float((np.sum(null >= obs) + 1) / (B + 1)))
    with np.errstate(all="ignore"):
        out["_curve"] = (np.nanmean(Mev, axis=0) - np.nanmean(x)) / sd
    return out


WINS = {"pre20": tuple(es["pre_window"]), "pre40_21": (-40, -21), "post": tuple(es["post_window"])}
names = {"r": "r (동기화)", "conn": "① 단기 연결 (30일 상관)", "beta": "① 장기 연결 β",
         "hub": "② 허브 진폭 log A_SOX", "idio": "③ 개별 소음 log A_e", "snr": "허브/소음 비율 log"}
res_a = {k: study(ind[k].to_numpy(), WINS) for k in names}
print("\n(a) 고점 정렬 평균 (무작위 날짜 대비, 표준편차 단위; p_low=낮을 확률, p_high=높을 확률)")
for k, v in res_a.items():
    print(f"  {names[k]:22s} " + "  ".join(
        f"{w}: {v[w]['diff_sd']:+.2f}sd (p_low {v[w]['p_low']:.3f}, p_high {v[w]['p_high']:.3f})" for w in WINS))

# ---------------- (b) 사건별 r 최저일 ----------------
pct = {k: ok_all[k].rank(pct=True) for k in ("r", "conn", "beta", "hub", "idio", "snr")}
rows = []
for e, c in zip(ev.index, ev_pos):
    seg = ind["r"].iloc[c - 40:c]
    d = seg.idxmin()
    if d not in pct["r"].index:
        continue
    row = dict(event=e, day=str(d.date()), days_before_peak=int(c - pos[d]), r=float(ind.at[d, "r"]))
    for k in ("r", "conn", "beta", "hub", "idio", "snr"):
        row[f"{k}_pct"] = float(100 * pct[k][d])
    rows.append(row)
low = pd.DataFrame(rows).set_index("event")
print("\n(b) 사건마다 고점 전 40거래일 중 r 최저일의 백분위 (전체 기간 분포 기준)")
print(low.round(1).to_string())
# 전체 기간 r 하위 5% 날
thr = ok_all["r"].quantile(0.05)
lowdays = ok_all[ok_all["r"] <= thr]
low_all = {k: float(100 * pct[k].loc[lowdays.index].median()) for k in ("conn", "beta", "hub", "idio", "snr")}
print("전체 기간 r 하위 5% 날들의 백분위 중앙값:", {k: round(v, 1) for k, v in low_all.items()})

# ---------------- (c) 지표 하나로 만든 r̂ 의 V ----------------
def fit_r(cols):
    Xd = ok_all[list(cols)]
    Xm = np.column_stack([np.ones(len(Xd)), Xd.to_numpy()])
    b, *_ = np.linalg.lstsq(Xm, ok_all["r"].to_numpy(), rcond=None)
    rhat = pd.Series(np.nan, index=dates)
    rhat.loc[ok_all.index] = Xm @ b
    r2 = 1 - np.var(ok_all["r"].to_numpy() - Xm @ b) / np.var(ok_all["r"].to_numpy())
    return rhat, float(r2)


V_true = rolling_var(ind["r"], 30)
V_true[dates < ok_all.index[0]] = np.nan
sets = {"실제 r": None, "① 단기 연결": ("conn",), "① 장기 연결 β": ("beta",), "② 허브 진폭": ("hub",),
        "③ 개별 소음": ("idio",), "② + ③": ("hub", "idio"), "①②③ 전부": ("conn", "beta", "hub", "idio")}
res_c, curves_c = {}, {}
print("\n(c) r을 지표만으로 회귀한 r̂ 의 V = Var30[r̂]: 고점 전 20거래일 증가")
for lab, cols in sets.items():
    if cols is None:
        V, r2 = V_true, 1.0
    else:
        rhat, r2 = fit_r(cols)
        V = rolling_var(rhat, 30)
    st = study(V.to_numpy(), {"pre20": WINS["pre20"]})
    up = 100 * (st["pre20"]["obs"] / st["pre20"]["null"] - 1)
    res_c[lab] = dict(R2_r=r2, up_pct=up, p_high=st["pre20"]["p_high"])
    with np.errstate(all="ignore"):
        Vn = V.to_numpy().copy(); Vn[dates < start] = np.nan
        curves_c[lab] = np.nanmean(window_matrix(Vn, ev_pos), axis=0) / np.nanmean(Vn)
    print(f"  {lab:12s}: r 설명력 R² {r2:.3f}, 고점 전 V {up:+.0f}% (p {st['pre20']['p_high']:.3f})")

json.dump(dict(period=[str(ok_all.index[0].date()), str(ok_all.index[-1].date())],
               event_study={k: {w: v[w] for w in WINS} for k, v in res_a.items()},
               r_min_day_percentiles=low.reset_index().to_dict(orient="records"),
               low_r_days_percentile_median=low_all, fitted_r_V=res_c),
          open(RES / "mechanism.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

# ---------------- 그림 ----------------
plt = setup_matplotlib()
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
col = {"r": C_INK, "conn": C_BLUE, "hub": C_ORANGE, "idio": C_AQUA, "beta": C_VIOLET}
for k in ("r", "conn", "beta", "hub", "idio"):
    axs[0].plot(lags, pd.Series(res_a[k]["_curve"]).rolling(5, center=True, min_periods=1).mean(),
                color=col[k], lw=1.6 if k == "r" else 1.1, label=names[k])
axs[0].axvspan(-20, -1, color=C_ORANGE, alpha=.08, lw=0)
axs[0].axvline(0, color=C_INK2, lw=.8, ls=":"); axs[0].axhline(0, color=C_INK2, lw=.6)
axs[0].set_title("고점 정렬 평균 (전체 평균 대비, 표준편차 단위, 5일 평활)", fontsize=8.5)
axs[0].set_xlabel("고점 기준 거래일 k")
axs[0].legend(fontsize=6.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
colc = {"실제 r": C_INK, "① 단기 연결": C_BLUE, "① 장기 연결 β": C_VIOLET, "② 허브 진폭": C_ORANGE,
        "③ 개별 소음": C_AQUA, "② + ③": C_INK2, "①②③ 전부": "#999999"}
for lab, cv in curves_c.items():
    axs[1].plot(lags, cv, color=colc[lab], lw=1.6 if lab == "실제 r" else 1.0,
                ls="--" if lab in ("② + ③", "①②③ 전부") else "-", label=lab)
axs[1].axvspan(-20, -1, color=C_ORANGE, alpha=.08, lw=0)
axs[1].axvline(0, color=C_INK2, lw=.8, ls=":"); axs[1].axhline(1, color=C_INK2, lw=.6)
axs[1].set_title("지표로 만든 r̂ 의 V / 전체 평균", fontsize=8.5)
axs[1].set_xlabel("고점 기준 거래일 k")
axs[1].legend(fontsize=6.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
fig.savefig(FIG / "mechanism.pdf"); fig.savefig(FIG / "mechanism.png")
