"""14단계: 시뮬레이션 위상으로 만든 r의 30일 분산 V가 랠리 붕괴(고점) 전에 커지는가.

보고서와 같은 사건 연구: 고점 정렬 평균, 고점 전 20거래일 평균 T_pre vs 무작위 날짜 5,000묶음(단측 p),
고점 후 21거래일 T_post, 경보(직전 252일 90백분위 초과)의 고점 전 60거래일 적중 + 이항검정.

- r 두 가지: S  = S 10개사만 (모두 시뮬레이션 값)
             G  = 30개 종목 (S는 시뮬레이션 값, 나머지 20개는 실제)
- 시뮬레이션 두 가지: cont   = 2018-01-02에 한 번만 실제 θ로 시작, 이후 재초기화 없음
                       reinit = 분기마다 실제 θ로 재초기화, 재초기화 후 37거래일(30일 창 + r이 내려앉는 7일)의 V는 제외
- K 세 가지(full / quarterly / zero), 잡음은 잔차 재표집 200회.
- 비교 기준: 같은 기간·같은 제외 규칙으로 계산한 실제 r의 V (관측).
- 검증: 보고서 원래 설정(관측 r, 전 기간)으로 돌려 numbers30.tex 값이 나오는지 먼저 확인.

결과: results/var_event_study.json, figures/var_event_*.png/pdf
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

import simcore as sc
from common import (C_AQUA, C_BAND, C_BLUE, C_INK, C_INK2, C_ORANGE, C_VIOLET, FIG, RES, alarms, rolling_var,
                    setup_matplotlib)

cfg = sc.cfg
es = cfg["event_study"]
L = cfg["alarm"]["lookback_days"]
Q = cfg["alarm"]["quantile"]
B = es["random_draws"]
SEED = cfg["meta"]["random_seed"]
REPS = 200
EXCL = 37

dates = sc.dates
T = len(dates)
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
assert op.index.equals(dates)
ev = pd.read_csv(RES / "events.csv", parse_dates=["peak_date"]).set_index("event")
pos = {d: i for i, d in enumerate(dates)}
ev_pos = np.array([pos[d] for d in ev["peak_date"]])
NEV = len(ev_pos)
L0, L1 = es["window"]
lags = np.arange(L0, L1 + 1)
PRE, POST = es["pre_window"], es["post_window"]
LEAD = es["alarm_hit_windows"]["lead"]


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


def eligible(x, strict):
    valid = np.where(~np.isnan(x))[0]
    lo, hi = valid.min(), valid.max()
    elig = np.arange(lo - L0, hi - L1 + 1)
    if strict:
        elig = elig[~np.isnan(window_matrix(x, elig)).any(axis=1)]
    else:   # 재초기화 제외 구간 때문에 결측이 섞임: 고점 전·후 구간에 값이 하나라도 있으면 사용
        M = window_matrix(x, elig)
        elig = elig[~np.isnan(seg_mean(M, PRE)) & ~np.isnan(seg_mean(M, POST))]
    return elig


def make_draws(n_elig, rng):
    return np.array([rng.choice(n_elig, NEV, replace=False) for _ in range(B)])


def study(x, elig, draws, strict):
    Mev, Mel = window_matrix(x, ev_pos), window_matrix(x, elig)
    out = {}
    for nm, w in (("pre", PRE), ("post", POST)):
        obs = float(np.nanmean(seg_mean(Mev, w)))
        null = seg_mean(Mel, w)[draws].mean(axis=1)
        out[f"T_{nm}"] = obs
        out[f"null_{nm}"] = float(null.mean())
        out[f"p_{nm}"] = float((np.sum(null >= obs) + 1) / (B + 1))
    out["up_pct"] = 100 * (out["T_pre"] / out["null_pre"] - 1)
    if strict:
        al = alarms(pd.Series(x, index=dates), L, Q, L).to_numpy()
    else:   # 결측이 섞여 252일 중 유효값이 60개 이상이면 기준선 계산
        xs = pd.Series(x, index=dates)
        thr = xs.shift(1).rolling(L, min_periods=60).quantile(Q)
        al = (xs > thr).astype(float).to_numpy().copy()
        al[(thr.isna() | xs.isna()).to_numpy()] = np.nan
    a, b = LEAD

    def hit(c):
        if c + a < 0 or c + b >= T:
            return np.nan
        seg = al[c + a: c + b + 1]
        if strict:
            return np.nan if np.isnan(seg).any() else float(np.nansum(seg) > 0)
        return np.nan if np.isnan(seg).all() else float(np.nansum(seg) > 0)

    eh = np.array([hit(c) for c in ev_pos])
    p0 = float(np.nanmean([hit(c) for c in elig]))
    n_ok, n_hit = int(np.sum(~np.isnan(eh))), int(np.nansum(eh))
    out.update(n_hit=n_hit, n_eval=n_ok, p0=p0, binom_p=float(binom.sf(n_hit - 1, n_ok, p0)) if n_ok else np.nan)
    with np.errstate(all="ignore"):
        out["_curve"] = np.nanmean(Mev, axis=0)
    return out


# ---------------- 0. 검증: 보고서 수치 재현 ----------------
rng = np.random.default_rng(SEED)
r_full = op["r_causal_main"].to_numpy()
el_r = eligible(r_full, True)
_ = make_draws(len(el_r), rng)                       # 보고서는 r 사건연구를 먼저 돌림 (난수 순서 맞춤)
v_full = rolling_var(op["r_causal_main"], 30).to_numpy()
el_v = eligible(v_full, True)
chk = study(v_full, el_v, make_draws(len(el_v), rng), True)
print("검증 (보고서: T_pre 0.0487 / 0.0397, p 0.047, p_post 0.466, 적중 7/8, p0 51%, 이항 p 0.039)")
print(f"   재계산: T_pre {chk['T_pre']:.4f} / {chk['null_pre']:.4f}, p {chk['p_pre']:.3f}, "
      f"p_post {chk['p_post']:.3f}, 적중 {chk['n_hit']}/{chk['n_eval']}, p0 {100*chk['p0']:.0f}%, "
      f"이항 p {chk['binom_p']:.3f}")

# ---------------- 1. 관측 기준선 (시뮬레이션과 같은 기간·제외 규칙) ----------------
# E1(고점 2018-03-12)은 고점 전 구간이 시뮬레이션 시작 직후(θ̂가 실제 값에서 출발해 퍼지는 구간)와 겹쳐 제외
keep_ev = ev_pos - 60 >= sc.t_start + EXCL
print("시뮬레이션 분석에서 뺀 사건:", list(ev.index[~keep_ev]))
ev_pos = ev_pos[keep_ev]
NEV = len(ev_pos)
r_obs = {"S": np.abs(np.nanmean(np.exp(1j * sc.thS_obs), axis=1)), "G": r_full.copy()}
for k in r_obs:
    r_obs[k][:sc.t_start] = np.nan

excl_mask = np.zeros(T, bool)
for q, _qe in sc.seg_bounds:
    excl_mask[q:q + EXCL] = True


def V_of(r2d, mode):
    """r (reps, T) → V (reps, T)."""
    V = pd.DataFrame(r2d.T).rolling(30, min_periods=30).var().to_numpy().T.copy()
    if mode == "reinit":
        V[:, excl_mask] = np.nan
    else:   # 시작 직후 burn-in
        V[:, sc.t_start:sc.t_start + EXCL] = np.nan
    return V


MODES = ("cont", "reinit")
TAG = sys.argv[1] if len(sys.argv) > 1 else ""      # "noI" 면 K_I 항을 뺀 모델
if TAG == "noI":
    KINDS = ("full_noI", "quarterly_noI", "zero")
elif TAG == "shock":      # K=0, 잡음 구조만 바꿈
    KINDS = ("zero|indep", "zero|joint", "zero|jblock", "zero|common")
else:
    KINDS = ("full", "quarterly", "zero")
SUF = f"_{TAG}" if TAG else ""
results = dict(check_vs_report={k: v for k, v in chk.items() if not k.startswith("_")},
               reps=REPS, excluded_days_after_reinit=EXCL, sim_start=str(dates[sc.t_start].date()),
               K_full_sample={"with_K_I": [float(v) for v in sc.full_fit["K"]],
                              "without_K_I": [float(v) for v in sc.full_fit_noI["K"]]})
print("전 기간 K (K_I, K_S, K_E):", np.round(sc.full_fit["K"], 4), " K_I 제외:", np.round(sc.full_fit_noI["K"], 4))
curves = {}
srng = np.random.default_rng(SEED + 1)
for mode in MODES:
    strict = mode == "cont"
    for rt in ("S", "G"):
        Vo = V_of(r_obs[rt][None], mode)[0]
        elig = eligible(Vo, strict)
        draws = make_draws(len(elig), np.random.default_rng(SEED + 2))
        base = study(Vo, elig, draws, strict)
        scale = np.nanmean(Vo)
        curves[(mode, rt, "obs")] = base["_curve"] / scale
        results[f"{mode}_{rt}_observed"] = {k: v for k, v in base.items() if not k.startswith("_")}
        print(f"[{mode} r_{rt}] 관측: T_pre/무작위 {base['up_pct']:+.0f}%, p_pre {base['p_pre']:.3f}, "
              f"적중 {base['n_hit']}/{base['n_eval']} (p0 {100*base['p0']:.0f}%, 이항 p {base['binom_p']:.3f})")
        results.setdefault("_sim_cache", {})
        for kind in KINDS:
            key = (mode, kind)
            if key not in results["_sim_cache"]:
                results["_sim_cache"][key] = sc.simulate(kind, True, REPS, mode == "reinit", srng)
            th = results["_sim_cache"][key]
            r_sim = sc.r_from(th, rt)
            V = V_of(r_sim, mode)
            st = [study(V[k], elig, draws, strict) for k in range(REPS)]
            sc_k = np.array([np.nanmean(V[k]) for k in range(REPS)])
            cv = np.array([s["_curve"] / sc_k[k] for k, s in enumerate(st)])
            curves[(mode, rt, kind)] = cv
            arr = lambda f: np.array([s[f] for s in st], float)
            summ = dict(r_mean_sim=float(np.nanmean(r_sim[:, sc.t_start:])),
                        r_mean_obs=float(np.nanmean(r_obs[rt][sc.t_start:])),
                        up_pct_median=float(np.median(arr("up_pct"))),
                        up_pct_q05_q95=[float(v) for v in np.quantile(arr("up_pct"), [.05, .95])],
                        p_pre_median=float(np.median(arr("p_pre"))),
                        share_p_pre_lt_05=float(np.mean(arr("p_pre") < 0.05)),
                        p_post_median=float(np.median(arr("p_post"))),
                        hit_median=float(np.median(arr("n_hit"))), n_eval=int(st[0]["n_eval"]),
                        p0_median=float(np.median(arr("p0"))),
                        share_binom_p_lt_05=float(np.mean(arr("binom_p") < 0.05)))
            results[f"{mode}_{rt}_{kind}"] = summ
            print(f"   {kind:13s}: 평균 r {summ['r_mean_sim']:.2f} (실제 {summ['r_mean_obs']:.2f}), T_pre/무작위 중앙값 {summ['up_pct_median']:+.0f}% "
                  f"(90%: {summ['up_pct_q05_q95'][0]:+.0f}~{summ['up_pct_q05_q95'][1]:+.0f}), "
                  f"p_pre 중앙값 {summ['p_pre_median']:.3f}, p<0.05 비율 {100*summ['share_p_pre_lt_05']:.0f}%, "
                  f"적중 중앙값 {summ['hit_median']:.0f}/{summ['n_eval']}, 이항 p<0.05 비율 "
                  f"{100*summ['share_binom_p_lt_05']:.0f}%")
results.pop("_sim_cache")
json.dump(results, open(RES / f"var_event_study{SUF}.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

# ---------------- 그림 ----------------
plt = setup_matplotlib()
colk = {"full": C_BLUE, "quarterly": C_ORANGE, "zero": C_INK2, "full_noI": C_BLUE, "quarterly_noI": C_ORANGE}
labk = {"full": "시뮬: 전 기간 K", "quarterly": "시뮬: 분기별 K", "zero": "시뮬: K=0",
        "full_noI": "시뮬: 전 기간 K_S·K_E", "quarterly_noI": "시뮬: 분기별 K_S·K_E",
        "zero|indep": "종목별 독립 잡음", "zero|joint": "같은 날 묶음 잡음 (날짜 무작위)",
        "zero|jblock": "20일 구간 묶음 잡음 (날짜 무작위)", "zero|common": "실제 시점 공통 충격 + 독립 고유 잡음"}
colk.update({"zero|indep": C_INK2, "zero|joint": C_BLUE, "zero|jblock": C_VIOLET, "zero|common": C_AQUA})
title_mode = {"cont": "재초기화 없음 (2018-01-02부터 연속)", "reinit": f"분기 재초기화, 재초기화 후 {EXCL}거래일 제외"}
title_rt = {"S": "r: S 10개사 (전부 시뮬레이션)", "G": "r: 30개 종목 (S만 시뮬레이션, 20개는 실제)"}
for mode in MODES:
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=False)
    for ax, rt in zip(axs, ("S", "G")):
        ax.axvspan(PRE[0], PRE[1], color=C_ORANGE, alpha=.10, lw=0)
        ax.axvline(0, color=C_INK2, lw=.8, ls=":")
        ax.axhline(1, color=C_INK2, lw=.6)
        for kind in KINDS:
            cv = curves[(mode, rt, kind)]
            m = np.nanmean(cv, axis=0)
            ax.plot(lags, m, color=colk[kind], lw=1.1, label=f"{labk[kind]} (200회 평균)")
            if kind.startswith("quarterly") or kind.endswith("common"):
                lo, hi = np.nanquantile(cv, [.05, .95], axis=0)
                ax.fill_between(lags, lo, hi, color=colk[kind], alpha=.15, lw=0, label=f"{labk[kind]} 90% 범위")
        ax.plot(lags, curves[(mode, rt, "obs")], color=C_INK, lw=1.6, label="실제 (같은 기간)")
        ax.set_title(title_rt[rt], fontsize=8.5)
        ax.set_xlabel("고점 기준 거래일 k")
    axs[0].set_ylabel("V(k) / 전체 평균 V")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    extra = {"noI": "  (K_I 항 제외 모델)", "shock": "  (K=0, 잡음 구조 비교)"}.get(TAG, "")
    fig.suptitle(f"고점 정렬 평균 V = Var30[r]  —  {title_mode[mode]}{extra}", fontsize=9.5)
    fig.savefig(FIG / f"var_event_{mode}{SUF}.pdf"); fig.savefig(FIG / f"var_event_{mode}{SUF}.png")
print("저장 완료")
