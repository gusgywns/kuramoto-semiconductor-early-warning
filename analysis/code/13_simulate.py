"""13단계: 식 (5)로 S 10개사의 위상을 직접 생성하고, 주가로 되돌린다.

  θ̂_i(t+1) = θ̂_i(t) + ω_i + K_I r_{-i} sin(ψ_{-i} − θ̂_i)
                      + K_S Σ_{j∈S} a_ij(t) sin(θ̂_j − θ̂_i) + K_E Σ_{j∈E} a_ij(t) sin(θ_j − θ̂_i) + ε_i(t)

- S 10개사만 시뮬레이션. G의 나머지 20개와 E(AAPL·ASML·NVDA)는 실제 측정 위상을 그대로 쓴다.
- a_ij(t): 공시 기간별 계단함수 (05_coupling.build_A, value_main).
- 분기 시작일마다 θ̂_S 를 실제 θ_S 로 다시 맞추고(재초기화) 그 분기 동안 자유롭게 진행.
- K 3종:  full      = 전 기간(2017-01~) 한 번 추정한 K
          quarterly = 분기별 K (분기 시작 전 250거래일로 추정, results/coupling_main.csv 와 같은 방법)
          zero      = K=0 (결합 없음, ω와 잡음만) — 비교 기준
- ε 2종:  det  = ε=0
          boot = 그 추정 창의 회귀 잔차를 종목별로 무작위 복원추출 (M회 반복)
- 주가 역변환: 실제 로그수익률에서 5~20일 대역 성분 A cosθ 를 빼고 A cosθ̂ 로 바꿔 넣은 뒤 누적.
  (진폭 A(t)와 대역 밖 성분은 실제 값)

결과: results/sim_*.csv, results/sim_summary.json, figures/sim_*.pdf/png
"""
import importlib.util
import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from common import (C_BLUE, C_INK, C_INK2, C_ORANGE, C_AQUA, FIG, RES, ROOT, _analytic_kernel, _warmup_mask,
                    bandpass_sos, load_cfg, load_prices, log_returns, rolling_var, setup_matplotlib)

spec = importlib.util.spec_from_file_location("cp", ROOT / "code" / "05_coupling.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

cfg = load_cfg()
S, G, NODES, nid, E_nodes = cp.S, cp.G, cp.NODES, cp.nid, cp.E_nodes
nS = len(S)
W_FIT = cfg["coupling"]["window"]
M = 200                                   # 잡음 반복 수
rng = np.random.default_rng(cfg["meta"]["random_seed"])

# ---------------- 관측 위상, a_ij, 회귀 배열 ----------------
theta = cp.load_theta("main")
dates = theta.index
T = len(dates)
A = cp.build_A(dates, "value_main", "zero")
y, X = cp.design(theta, A)

# ---------------- 진폭 A(t): 위상과 같은 인과 해석신호 ----------------
px = load_prices(cfg)
ret = log_returns(px).reindex(dates)
pc = cfg["phase"]
sos = bandpass_sos(pc["bands_days"]["main"], pc["filter"]["order"])
Wc = pc["causal"]["window"]


def analytic_causal(x):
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


Z = np.column_stack([analytic_causal(ret[s].to_numpy(float)) for s in S])   # (T, 10)
amp = np.abs(Z)
band_obs = np.real(Z)                                                      # = A cos θ
chk = np.nanmax(np.abs(cp.wrap(np.angle(Z) - theta[S].to_numpy())))
print(f"위상 재계산 점검: 저장된 θ와의 최대 차이 {chk:.2e} rad")

# ---------------- 파라미터 추정 ----------------
qs = [q for q in cp.quarter_starts(dates) if q - 1 - W_FIT >= 0]
a0 = dates.searchsorted(pd.Timestamp(cfg["data"]["analysis_start"]))


def fit(sl, K=None):
    """창 sl에서 K(주어지면 고정), ω_i, 종목별 잔차를 구한다."""
    yw, Xw = y[sl], X[sl]
    if K is None:
        K, _, ok = cp.within_ols(yw, Xw)
        K = np.nan_to_num(K)
    else:
        ok = ~np.isnan(yw) & ~np.isnan(Xw).any(axis=2)
    pred = np.einsum("tik,k->ti", np.nan_to_num(Xw), K)
    e = np.where(ok, yw - pred, np.nan)
    omega = np.nanmean(e, axis=0)
    res = [e[ok[:, i], i] - omega[i] for i in range(nS)]
    return dict(K=np.asarray(K, float), omega=omega, res=res)


full_fit = fit(slice(a0, T - 1))
zero_full = fit(slice(a0, T - 1), K=np.zeros(3))
q_fit = {q: fit(slice(q - 1 - W_FIT, q - 1)) for q in qs}

# 저장된 분기별 K와 같은지 확인
cm = pd.read_csv(RES / "coupling_main.csv")
kq = np.array([q_fit[q]["K"] for q in qs])
print("분기별 K 재현 최대 차이:", float(np.nanmax(np.abs(kq - cm[["K_I", "K_S", "K_E"]].to_numpy()[:len(qs)]))))
print("전 기간 K:", dict(zip(("K_I", "K_S", "K_E"), np.round(full_fit["K"], 4))))

# ---------------- 시뮬레이션 ----------------
thG_obs = theta[G].to_numpy()
thN_obs = theta[NODES].to_numpy()
thS_obs = theta[S].to_numpy()
G_S_idx = [G.index(s) for s in S]
G_rest = [k for k in range(len(G)) if k not in G_S_idx]
E_cols = list(range(nS, len(NODES)))
seg_bounds = list(zip(qs, qs[1:] + [T]))
t_start = qs[0]


def params_for(kind, q):
    if kind == "full":
        return full_fit
    if kind == "zero":
        return zero_full
    return q_fit[q]


def simulate(kind, noise, reps):
    """반환: θ̂ (reps, T, 10), 시뮬레이션 밖 구간은 NaN."""
    out = np.full((reps, T, nS), np.nan)
    for q, qe in seg_bounds:
        p = params_for(kind, q)
        K, om = p["K"], p["omega"]
        th = np.repeat(thS_obs[q][None, :], reps, axis=0)       # 재초기화
        th = np.where(np.isnan(th), 0.0, th)
        out[:, q] = th
        for t in range(q, qe - 1):
            zr = np.exp(1j * thG_obs[t, G_rest])
            zr_sum = np.nansum(zr)
            nr = np.sum(~np.isnan(zr))
            zS = np.exp(1j * th)                                  # (reps, 10)
            z_mi = (zr_sum + zS.sum(axis=1, keepdims=True) - zS) / (nr + nS - 1)
            x_I = np.imag(z_mi * np.exp(-1j * th))
            a = np.nan_to_num(A[t])                               # (10, nodes)
            aS = a[:, :nS].copy(); np.fill_diagonal(aS, 0.0)
            x_S = np.einsum("ij,rij->ri", aS, np.sin(th[:, None, :] - th[:, :, None]))
            thE = thN_obs[t, E_cols]
            dE = np.sin(thE[None, None, :] - th[:, :, None])
            x_E = np.einsum("ij,rij->ri", a[:, E_cols], np.nan_to_num(dE))
            step = om + K[0] * x_I + K[1] * x_S + K[2] * x_E
            if noise:
                eps = np.column_stack([rng.choice(p["res"][i], size=reps) for i in range(nS)])
                step = step + eps
            th = cp.wrap(th + step)
            out[:, t + 1] = th
    return out


RUNS = {}
for kind in ("full", "quarterly", "zero"):
    for noise in (False, True):
        nm = f"{kind}_{'boot' if noise else 'det'}"
        RUNS[nm] = simulate(kind, noise, M if noise else 1)
        print("done", nm)

# ---------------- 지표 ----------------
sim_mask = np.zeros(T, bool); sim_mask[t_start:] = True
days_since = np.full(T, -1)
for q, qe in seg_bounds:
    days_since[q:qe] = np.arange(qe - q)
H = 63


def tracking_curve(th_hat):
    """재초기화 후 h일째의 평균 cos(θ̂−θ) (반복·종목·분기 평균)."""
    c = np.cos(th_hat - thS_obs[None])                         # (reps, T, 10)
    return np.array([np.nanmean(c[:, days_since == h]) for h in range(H)])


def order_r(th_hat_S, cols="G"):
    """θ̂_S로 바꿔 넣은 r (반복별). cols='S'면 S 10개만."""
    zS = np.exp(1j * th_hat_S)                                  # (reps, T, 10)
    if cols == "S":
        return np.abs(zS.mean(axis=2))
    zr = np.exp(1j * thG_obs[:, G_rest])
    zr_sum = np.nansum(zr, axis=1); nr = np.sum(~np.isnan(zr), axis=1)
    return np.abs((zr_sum[None] + zS.sum(axis=2)) / (nr[None] + nS))


r_obs_G = np.abs(np.nanmean(np.exp(1j * thG_obs), axis=1))
r_obs_S = np.abs(np.nanmean(np.exp(1j * thS_obs), axis=1))
V_obs = rolling_var(pd.Series(r_obs_G, index=dates), 30).to_numpy()

logP0 = np.log(px[S].reindex(dates).to_numpy())
r_actual = ret[S].to_numpy()


def prices(th_hat):
    """대역 성분 교체 후 로그주가 (reps, T, 10). t_start에서 실제 주가와 같게 시작."""
    band_hat = amp[None] * np.cos(th_hat)
    r_hat = r_actual[None] - band_obs[None] + band_hat
    r_hat[:, :t_start + 1] = 0.0
    r_hat = np.nan_to_num(r_hat)
    return logP0[t_start][None, None, :] + np.cumsum(r_hat, axis=1), band_hat


def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


summary = dict(K_full=dict(zip(("K_I", "K_S", "K_E"), map(float, full_fit["K"]))),
               sim_start=str(dates[t_start].date()), sim_end=str(dates[-1].date()), reps_boot=M,
               n_segments=len(seg_bounds), runs={})
curves, logP_hat, band_corr_series = {}, {}, {}
sl = slice(t_start, T)
for nm, th_hat in RUNS.items():
    cur = tracking_curve(th_hat)
    curves[nm] = cur
    rG = order_r(th_hat); rS = order_r(th_hat, "S")
    Vh = np.array([rolling_var(pd.Series(rG[k]), 30).to_numpy() for k in range(len(rG))])
    lp, band_hat = prices(th_hat)
    logP_hat[nm] = lp
    bc = [np.mean([corr(band_hat[k, sl, i], band_obs[sl, i]) for i in range(nS)]) for k in range(len(th_hat))]
    rc = [np.mean([corr(r_actual[sl, i] - band_obs[sl, i] + band_hat[k, sl, i], r_actual[sl, i])
                   for i in range(nS)]) for k in range(len(th_hat))]
    end_gap = (lp[:, -1, :] - logP0[-1][None]).mean(axis=0)     # 종목별 마지막 날 로그주가 차이
    rmse = np.sqrt(np.nanmean((lp[:, sl, :] - logP0[None, sl, :]) ** 2, axis=(0, 1)))
    summary["runs"][nm] = dict(
        track_h1=float(cur[1]), track_h5=float(cur[5]), track_h20=float(cur[20]), track_h60=float(cur[60]),
        phase_cos_all=float(np.nanmean(np.cos(th_hat[:, sl] - thS_obs[None, sl]))),
        band_corr=float(np.mean(bc)), return_corr=float(np.mean(rc)),
        r_S_mean_sim=float(np.nanmean(rS[:, sl])), r_S_mean_obs=float(np.nanmean(r_obs_S[sl])),
        corr_r_S=float(np.mean([corr(rS[k, sl], r_obs_S[sl]) for k in range(len(rS))])),
        corr_r_G=float(np.mean([corr(rG[k, sl], r_obs_G[sl]) for k in range(len(rG))])),
        corr_V30=float(np.mean([corr(Vh[k, sl], V_obs[sl]) for k in range(len(Vh))])),
        logprice_rmse=dict(zip(S, map(float, rmse))),
        end_logprice_gap=dict(zip(S, map(float, end_gap))))

json.dump(summary, open(RES / "sim_summary.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
pd.DataFrame(curves, index=pd.Index(range(H), name="days_since_reinit")).to_csv(RES / "sim_tracking.csv",
                                                                                   float_format="%.5f")
for nm in ("full_det", "quarterly_det", "zero_det"):
    pd.DataFrame(RUNS[nm][0], index=dates, columns=S).iloc[t_start:].to_csv(RES / f"sim_theta_{nm}.csv",
                                                                            float_format="%.5f")
    pd.DataFrame(np.exp(logP_hat[nm][0]), index=dates, columns=S).iloc[t_start:].to_csv(
        RES / f"sim_price_{nm}.csv", float_format="%.4f")
for nm in ("full_boot", "quarterly_boot", "zero_boot"):
    q = np.exp(np.quantile(logP_hat[nm][:, t_start:], [0.05, 0.5, 0.95], axis=0))
    out = {f"{s}_{lab}": q[k, :, i] for i, s in enumerate(S) for k, lab in enumerate(("q05", "q50", "q95"))}
    pd.DataFrame(out, index=dates[t_start:]).to_csv(RES / f"sim_price_{nm}_quantiles.csv", float_format="%.4f")

# ---------------- 그림 ----------------
plt = setup_matplotlib()
cols = {"full": C_BLUE, "quarterly": C_ORANGE, "zero": C_INK2}
labs = {"full": "전 기간 K", "quarterly": "분기별 K", "zero": "K=0 (결합 없음)"}

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for kind in ("full", "quarterly", "zero"):
    ax.plot(curves[f"{kind}_det"], color=cols[kind], lw=1.5, label=f"{labs[kind]}, ε=0")
    ax.plot(curves[f"{kind}_boot"], color=cols[kind], lw=1.0, ls="--", label=f"{labs[kind]}, 잔차 재표집")
ax.axhline(0, color=C_INK, lw=.7)
ax.set_xlabel("재초기화 후 거래일 h"); ax.set_ylabel("평균 cos(θ̂ − θ)")
ax.set_title("시뮬레이션 위상이 실제 위상을 따라가는 정도 (S 10개사, 2018~2026 분기 평균)")
ax.legend(fontsize=7, ncol=2)
fig.savefig(FIG / "sim_tracking.pdf"); fig.savefig(FIG / "sim_tracking.png")

show = ["AMAT", "ICHR", "MU"]
fig, axs = plt.subplots(len(show), 1, figsize=(7.2, 7.0), sharex=True)
d = dates[t_start:]
for ax, s in zip(axs, show):
    i = S.index(s)
    ax.plot(d, np.exp(logP0[t_start:, i]), color=C_INK, lw=1.4, label="실제 주가")
    for kind in ("full", "quarterly", "zero"):
        ax.plot(d, np.exp(logP_hat[f"{kind}_det"][0, t_start:, i]), color=cols[kind], lw=.9,
                label=f"시뮬레이션: {labs[kind]}, ε=0")
    qb = np.exp(np.quantile(logP_hat["quarterly_boot"][:, t_start:, i], [0.05, 0.95], axis=0))
    ax.fill_between(d, qb[0], qb[1], color=C_ORANGE, alpha=.18, lw=0, label="분기별 K + 잔차 재표집 90% 구간")
    ax.set_yscale("log"); ax.set_ylabel(f"{s} (로그)")
axs[0].legend(fontsize=6.8, ncol=2, loc="upper left")
axs[0].set_title("θ̂ → 주가 역변환 (5~20일 대역 성분만 교체, 진폭과 대역 밖 성분은 실제 값)")
fig.savefig(FIG / "sim_prices.pdf"); fig.savefig(FIG / "sim_prices.png")

fig, ax = plt.subplots(figsize=(7.2, 2.8))
roll = lambda v: pd.Series(v, index=dates).rolling(20).mean().iloc[t_start:]
ax.plot(d, roll(r_obs_S), color=C_INK, lw=1.4, label="실제 r (S 10개사)")
for kind in ("full", "quarterly", "zero"):
    rS = order_r(RUNS[f"{kind}_boot"], "S").mean(axis=0)
    ax.plot(d, roll(rS), color=cols[kind], lw=.9, label=f"시뮬레이션 r: {labs[kind]} (잔차 재표집 평균)")
ax.set_ylabel("r, 20일 이동평균")
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.set_title("S 10개사의 동기화 정도: 실제 vs 시뮬레이션")
fig.savefig(FIG / "sim_r.pdf"); fig.savefig(FIG / "sim_r.png")

print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)}
                  for k, v in summary["runs"].items()}, indent=1, ensure_ascii=False))
