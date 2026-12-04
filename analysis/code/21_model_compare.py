"""21단계: 두 동기화 모형이 실제 r, V(그림 3)를 재현하는지 비교한다.

모형 A (상호 결합, 식 (11)): S 10개사 위상을 Δθ_i = ω_i + K_I(…) + K_S(…) + K_E(…) + ε_i 로 생성
    (전 기간 K, 잔차 재표집, 2018-01-02 한 번 시작 후 재초기화 없음 — simcore.simulate('full', …)).
모형 B (SOX 공통 구동): 각 종목 수익률을 x̂_i(t) = β_i·x_SOX(t) + ẽ_i(t) 로 생성
    β_i 는 전 기간 회귀계수, x_SOX 는 실제 SOX 수익률(실제 시점 그대로),
    ẽ_i 는 실제 잔차 e_i = x_i − β_i x_SOX 를 종목마다 독립인 무작위 일수만큼 원형 이동한 것
    (크기·자기상관은 유지, 시점 정보는 제거). 이후 보고서와 같은 인과 위상(ecHT, 5~20일) → r → V.
    점검: 이동하지 않으면(ẽ = e) 실제 수익률과 같아 실제 r 이 그대로 나와야 한다.
평가 (보고서와 같은 사건 연구):
    G(30개) r: 모형 B vs 실제, 전 기간, 9개 사건.
    S(10개) r: 모형 A, 모형 B vs 실제, 모형 A 시뮬레이션 기간(2018-01-02 + 37일 이후), E2–E9.
지표: 평균 r, 실제 r 과의 일별 상관, 고점 28–24거래일 전 r ≤ 0.26 인 사건 수, 고점 전 20거래일 V 증가율과 p,
      경보 적중(60거래일)과 이항 p.
결과: results/model_compare.json, figures/rep_models.pdf/png
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binom

import simcore as sc
from common import (C_BLUE, C_INK, C_INK2, C_ORANGE, FIG, RES, alarms, load_cfg, load_prices, log_returns,
                    order_parameter, phases, rolling_var, setup_matplotlib)

cfg = load_cfg()
es = cfg["event_study"]
L = cfg["alarm"]["lookback_days"]
Q = cfg["alarm"]["quantile"]
B = es["random_draws"]
SEED = cfg["meta"]["random_seed"]
G, S = cfg["data"]["G"], cfg["data"]["S"]
band = cfg["phase"]["bands_days"]["main"]
REPS_A, REPS_B = 100, 100
BURN = 37

px = load_prices(cfg)
ret = log_returns(px)
dates = ret.index
assert dates.equals(sc.dates)
sox = ret["^SOX"]
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date"]).set_index("event")
pos = {d: i for i, d in enumerate(dates)}
ev_all = np.array([pos[d] for d in ev["peak_date"]])
L0, L1 = es["window"]
lags = np.arange(L0, L1 + 1)
PRE = es["pre_window"]
T = len(dates)

# ---------------- 사건 연구 (보고서와 같은 계산) ----------------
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


def eligible(x):
    valid = np.where(~np.isnan(x))[0]
    el = np.arange(valid.min() - L0, valid.max() - L1 + 1)
    return el[~np.isnan(window_matrix(x, el)).any(axis=1)]


def study(V, ev_pos, elig, draws):
    Mev, Mel = window_matrix(V, ev_pos), window_matrix(V, elig)
    obs = float(np.nanmean(seg_mean(Mev, PRE)))
    null = seg_mean(Mel, PRE)[draws].mean(axis=1)
    al = alarms(pd.Series(V, index=dates), L, Q, L).to_numpy()

    def hit(c):
        if c - 60 < 0 or c >= T:
            return np.nan
        s = al[c - 60:c]
        return np.nan if np.isnan(s).any() else float(np.nansum(s) > 0)

    eh = np.array([hit(c) for c in ev_pos])
    n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
    p0 = float(np.nanmean([hit(c) for c in elig]))
    with np.errstate(all="ignore"):
        curve = np.nanmean(Mev, axis=0)
    return dict(up_pct=100 * (obs / null.mean() - 1), p_pre=float((np.sum(null >= obs) + 1) / (B + 1)),
                n_hit=n_hit, n_eval=n_ok, p0=p0, binom_p=float(binom.sf(n_hit - 1, n_ok, p0)) if n_ok else np.nan,
                curve=curve, scale=float(np.nanmean(V)))


def r_drops(r, ev_pos):
    """고점 28–24거래일 전에 r ≤ 0.26(소수 둘째 자리 반올림 기준, 즉 < 0.265)인 날이 있는 사건 수."""
    return int(sum(np.nanmin(r[c - 28:c - 23]) < 0.265 for c in ev_pos))


def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def summarize(rows):
    arr = lambda k: np.array([r[k] for r in rows], float)
    s = {}
    for k in ("r_mean", "r_corr", "r_drops", "up_pct", "p_pre", "n_hit", "binom_p"):
        v = arr(k)
        s[k] = dict(median=float(np.median(v)), q05=float(np.quantile(v, .05)), q95=float(np.quantile(v, .95)))
    s["share_p_pre_lt_05"] = float(np.mean(arr("p_pre") < .05))
    s["share_binom_lt_05"] = float(np.mean(arr("binom_p") < .05))
    s["n_eval"] = int(rows[0]["n_eval"])
    return s


# ---------------- 실제 위상과 점검 ----------------
th_act = phases(ret, G, band, "causal", cfg)
rG_act = order_parameter(th_act[G])["r"].to_numpy()
rS_act = order_parameter(th_act[S], min_n=8)["r"].to_numpy()
print("실제 r 재현 최대 차이:", float(np.nanmax(np.abs(rG_act - op["r_causal_main"].to_numpy()))))

ok_b = ~np.isnan(ret[G]).any(axis=1) & ~np.isnan(sox)
beta = {c: float(np.cov(ret[c][ret[c].notna() & sox.notna()], sox[ret[c].notna() & sox.notna()])[0, 1]
                  / sox[ret[c].notna() & sox.notna()].var()) for c in G}
resid = pd.DataFrame({c: ret[c] - beta[c] * sox for c in G})
bv = np.array([v for v in beta.values() if np.isfinite(v)])
print(f"β ({len(bv)}개 종목) 평균: {bv.mean():.2f}, 범위: {bv.min():.2f} ~ {bv.max():.2f}")


def model_b_returns(shift):
    out = {}
    for c in G:
        e = resid[c].to_numpy().copy()
        v = np.where(~np.isnan(e))[0]
        if len(v) == 0:                    # 가격 자료가 없는 종목(QRVO): 실제 분석과 같이 빈 칸
            out[c] = e
            continue
        lo, hi = v.min(), v.max() + 1
        if shift is not None:
            e[lo:hi] = np.roll(e[lo:hi], shift[c])
        out[c] = beta[c] * sox.to_numpy() + e
    return pd.DataFrame(out, index=dates)


chk = order_parameter(phases(model_b_returns(None), G, band, "causal", cfg)[G])["r"].to_numpy()
print("모형 B 점검(이동 없음) r 최대 차이:", float(np.nanmax(np.abs(chk - rG_act))))

# ---------------- G(30개) 패널: 실제 vs 모형 B, 전 기간 ----------------
VG_act = rolling_var(pd.Series(rG_act), 30).to_numpy()
rng = np.random.default_rng(SEED)
el_r = eligible(rG_act)
_ = [rng.choice(len(el_r), len(ev_all), replace=False) for _ in range(B)]      # 보고서 난수 순서
elG = eligible(VG_act)
drawsG = np.array([rng.choice(len(elG), len(ev_all), replace=False) for _ in range(B)])
actG = study(VG_act, ev_all, elG, drawsG)
actG.update(r_mean=float(np.nanmean(rG_act[elG.min():])), r_corr=1.0, r_drops=r_drops(rG_act, ev_all))
print(f"\n[G 30개] 실제: 평균 r {actG['r_mean']:.3f}, r 급락 사건 {actG['r_drops']}/9, 고점 전 V {actG['up_pct']:+.0f}% "
      f"(p {actG['p_pre']:.3f}), 적중 {actG['n_hit']}/{actG['n_eval']} (이항 p {actG['binom_p']:.3f})")

# ---------------- S(10개) 패널 공통 기간 ----------------
s0 = sc.t_start + BURN
mask_S = np.zeros(T, bool); mask_S[s0:] = True
evS = ev_all[ev_all - 60 >= s0]


def V_S(r):
    V = rolling_var(pd.Series(r), 30).to_numpy().copy()
    V[~mask_S] = np.nan
    return V


VS_act = V_S(rS_act)
elS = eligible(VS_act)
rngS = np.random.default_rng(SEED + 2)
drawsS = np.array([rngS.choice(len(elS), len(evS), replace=False) for _ in range(B)])
actS = study(VS_act, evS, elS, drawsS)
actS.update(r_mean=float(np.nanmean(rS_act[mask_S])), r_corr=1.0, r_drops=r_drops(rS_act, evS))
print(f"[S 10개] 실제: 평균 r {actS['r_mean']:.3f}, r 급락 사건 {actS['r_drops']}/{len(evS)}, 고점 전 V "
      f"{actS['up_pct']:+.0f}% (p {actS['p_pre']:.3f}), 적중 {actS['n_hit']}/{actS['n_eval']} (이항 p {actS['binom_p']:.3f})")

# ---------------- 모형 B 반복 ----------------
rngB = np.random.default_rng(SEED + 3)
rowsBG, rowsBS, curvesBG, curvesBS = [], [], [], []
for k in range(REPS_B):
    shift = {c: int(rngB.integers(60, T - 60)) for c in G}
    thB = phases(model_b_returns(shift), G, band, "causal", cfg)
    rG = order_parameter(thB[G])["r"].to_numpy()
    rS = order_parameter(thB[S], min_n=8)["r"].to_numpy()
    st = study(rolling_var(pd.Series(rG), 30).to_numpy(), ev_all, elG, drawsG)
    st.update(r_mean=float(np.nanmean(rG[elG.min():])), r_corr=corr(rG, rG_act), r_drops=r_drops(rG, ev_all))
    rowsBG.append(st); curvesBG.append(st["curve"] / st["scale"])
    st = study(V_S(rS), evS, elS, drawsS)
    st.update(r_mean=float(np.nanmean(rS[mask_S])), r_corr=corr(rS[mask_S], rS_act[mask_S]), r_drops=r_drops(rS, evS))
    rowsBS.append(st); curvesBS.append(st["curve"] / st["scale"])
    if k % 20 == 0:
        print(f"  모형 B {k+1}/{REPS_B}")

# ---------------- 모형 A 반복 ----------------
thA = sc.simulate("full", True, REPS_A, False, np.random.default_rng(SEED + 4))
rowsAS, curvesAS = [], []
for k in range(REPS_A):
    rS = sc.r_from(thA[k], "S")
    st = study(V_S(rS), evS, elS, drawsS)
    st.update(r_mean=float(np.nanmean(rS[mask_S])), r_corr=corr(rS[mask_S], rS_act[mask_S]), r_drops=r_drops(rS, evS))
    rowsAS.append(st); curvesAS.append(st["curve"] / st["scale"])

res = dict(beta=beta,
           G=dict(actual={k: v for k, v in actG.items() if k not in ("curve", "scale")}, model_B=summarize(rowsBG)),
           S=dict(events=[str(ev.index[list(ev_all).index(c)]) for c in evS],
                  actual={k: v for k, v in actS.items() if k not in ("curve", "scale")},
                  model_A=summarize(rowsAS), model_B=summarize(rowsBS)))
json.dump(res, open(RES / "model_compare.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)


def line(name, s):
    m = lambda k: s[k]["median"]
    return (f"  {name:8s} 평균 r {m('r_mean'):.3f}, 실제와 상관 {m('r_corr'):.2f}, r 급락 사건 {m('r_drops'):.0f}, "
            f"고점 전 V {m('up_pct'):+.0f}% [{s['up_pct']['q05']:+.0f}, {s['up_pct']['q95']:+.0f}] "
            f"(p 중앙값 {m('p_pre'):.3f}, p<0.05 {100*s['share_p_pre_lt_05']:.0f}%), "
            f"적중 {m('n_hit'):.0f}/{s['n_eval']} (이항 p<0.05 {100*s['share_binom_lt_05']:.0f}%)")


print("\n[G 30개] 모형 B (중앙값 [5%, 95%])")
print(line("모형 B", res["G"]["model_B"]))
print(f"[S 10개, {', '.join(res['S']['events'])}]")
print(line("모형 A", res["S"]["model_A"]))
print(line("모형 B", res["S"]["model_B"]))

# ---------------- 그림 ----------------
plt = setup_matplotlib()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7))
for ax, act, cvs, title in ((axs[0], actG, [("모형 B", curvesBG, C_ORANGE)], "30개 종목 (전 기간, 9건)"),
                            (axs[1], actS, [("모형 A", curvesAS, C_BLUE), ("모형 B", curvesBS, C_ORANGE)],
                             "S 10개사 (2018-02 이후, 8건)")):
    ax.axvspan(PRE[0], PRE[1], color=C_ORANGE, alpha=.08, lw=0)
    ax.axvline(0, color=C_INK2, lw=.8, ls=":"); ax.axhline(1, color=C_INK2, lw=.6)
    for lab, cv, col in cvs:
        cv = np.array(cv)
        lo, hi = np.nanquantile(cv, [.05, .95], axis=0)
        ax.fill_between(lags, lo, hi, color=col, alpha=.15, lw=0)
        ax.plot(lags, np.nanmean(cv, axis=0), color=col, lw=1.2, label=f"{lab} (평균, 90% 범위)")
    ax.plot(lags, act["curve"] / act["scale"], color=C_INK, lw=1.5, label="실제")
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("고점 기준 거래일 $k$", fontsize=8)
axs[0].set_ylabel("$V(k)$ / 전체 평균", fontsize=8)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06))
fig.savefig(FIG / "rep_models.pdf"); fig.savefig(FIG / "rep_models.png")
print("저장 완료")
