"""15단계: 동기화가 어디서 오는가 — 수익률의 공통 성분을 빼고 위상을 다시 계산한다.

수익률 세 가지로 같은 인과 위상(ecHT, 5~20일)과 r, V = Var30[r]을 계산한다.
  orig   실제 로그수익률 (보고서와 같음)
  noSOX  SOX 지수 성분 제거: ret_i − β_i(t)·ret_SOX, β_i(t)는 직전 250거래일 회귀 (미래 정보 없음)
  noMean 업종 평균 제거: ret_i − (G 30개 종목의 그날 평균 수익률)
추가로 각 종목 위상이 SOX 위상에 얼마나 묶여 있는지(위상 고정 값 PLV = |평균 e^{i(θ_i − θ_SOX)}|)를 본다.
고점 전 V 증가 검정은 보고서와 같은 방식(9개 사건, 무작위 날짜 5,000묶음, 단측 p).

결과: results/common_factor.json, figures/common_factor.png/pdf
"""
import json

import numpy as np
import pandas as pd

from common import (C_AQUA, C_BLUE, C_INK, C_INK2, C_ORANGE, FIG, RES, load_cfg, load_prices, log_returns,
                    order_parameter, phases, rolling_var, setup_matplotlib)

cfg = load_cfg()
G = cfg["data"]["G"]
S = cfg["data"]["S"]
band = cfg["phase"]["bands_days"]["main"]
es = cfg["event_study"]
B = es["random_draws"]
px = load_prices(cfg)
ret = log_returns(px)
sox = ret["^SOX"]
dates = ret.index

# ---- 수익률 변형 ----
beta = ret[G].rolling(250, min_periods=200).cov(sox).div(sox.rolling(250, min_periods=200).var(), axis=0).shift(1)
rets = {"orig": ret[G],
        "noSOX": ret[G] - beta.mul(sox, axis=0),
        "noMean": ret[G].sub(ret[G].mean(axis=1), axis=0)}
th = {k: phases(v, G, band, "causal", cfg) for k, v in rets.items()}
th_sox = phases(ret[["^SOX"]], ["^SOX"], band, "causal", cfg)["^SOX"]
r = {k: order_parameter(v)["r"] for k, v in th.items()}
r_S = {k: order_parameter(v[S], min_n=8)["r"] for k, v in th.items()}

op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
print("orig r 재현 최대 차이:", float((r["orig"] - op["r_causal_main"].reindex(dates)).abs().max()))

start = pd.Timestamp(cfg["data"]["analysis_start"])
per = dates >= start
plv = {k: float(np.nanmean([np.abs(np.nanmean(np.exp(1j * (th[k][c] - th_sox)[per]))) for c in G]))
       for k in th}

# ---- 고점 전 V 증가 (보고서 방식) ----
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


def study(x, seed):
    x = x.to_numpy(float)
    valid = np.where(~np.isnan(x))[0]
    elig = np.arange(valid.min() - L0, valid.max() - L1 + 1)
    elig = elig[~np.isnan(window_matrix(x, elig)).any(axis=1)]
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(len(elig), len(ev_pos), replace=False) for _ in range(B)])
    Mev, Mel = window_matrix(x, ev_pos), window_matrix(x, elig)
    out = {}
    for nm, w in (("pre", es["pre_window"]), ("post", es["post_window"])):
        obs = float(np.nanmean(seg_mean(Mev, w)))
        null = seg_mean(Mel, w)[draws].mean(axis=1)
        out[f"up_{nm}_pct"] = 100 * (obs / null.mean() - 1)
        out[f"p_{nm}"] = float((np.sum(null >= obs) + 1) / (B + 1))
    with np.errstate(all="ignore"):
        out["_curve"] = np.nanmean(Mev, axis=0) / np.nanmean(x)
    return out


res = {}
for k in th:
    for grp, rr in (("G", r[k]), ("S", r_S[k])):
        st = study(rolling_var(rr, 30), cfg["meta"]["random_seed"])
        res[f"{k}_{grp}"] = dict(r_mean=float(rr[per].mean()), **{a: b for a, b in st.items() if a != "_curve"})
        res[f"{k}_{grp}"]["_curve"] = st["_curve"]
        print(f"{k:6s} r_{grp}: 평균 r {rr[per].mean():.3f}, 고점 전 V {st['up_pre_pct']:+.0f}% (p {st['p_pre']:.3f}), "
              f"고점 후 {st['up_post_pct']:+.0f}% (p {st['p_post']:.3f})")
print("SOX 위상과의 위상 고정 값(PLV, 30개 평균):", {k: round(v, 3) for k, v in plv.items()})

json.dump(dict(plv_to_SOX=plv, results={k: {a: b for a, b in v.items() if a != "_curve"} for k, v in res.items()}),
          open(RES / "common_factor.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

plt = setup_matplotlib()
cols = {"orig": C_INK, "noSOX": C_ORANGE, "noMean": C_AQUA}
labs = {"orig": "실제 수익률 (보고서)", "noSOX": "SOX 성분 제거", "noMean": "업종 평균 제거"}
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2))
for k in th:
    axs[0].plot(r[k].loc[start:].rolling(20).mean(), color=cols[k], lw=1, label=labs[k])
    axs[1].plot(lags, res[f"{k}_G"]["_curve"], color=cols[k], lw=1.4, label=labs[k])
axs[0].set_title("30개 종목 r (20일 이동평균)", fontsize=9)
axs[0].set_ylabel("r")
axs[1].axvspan(*es["pre_window"], color=C_ORANGE, alpha=.1, lw=0)
axs[1].axvline(0, color=C_INK2, lw=.8, ls=":"); axs[1].axhline(1, color=C_INK2, lw=.6)
axs[1].set_title("고점 정렬 평균 V / 전체 평균 V (9개 사건)", fontsize=9)
axs[1].set_xlabel("고점 기준 거래일 k")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.savefig(FIG / "common_factor.pdf"); fig.savefig(FIG / "common_factor.png")
