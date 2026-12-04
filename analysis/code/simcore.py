"""식 (5) 위상 시뮬레이션 공통 부분 (13_simulate.py 와 같은 계산, 재초기화 여부를 고를 수 있게 함)."""
import importlib.util

import numpy as np
import pandas as pd

from common import ROOT, load_cfg

spec = importlib.util.spec_from_file_location("cp", ROOT / "code" / "05_coupling.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

cfg = load_cfg()
S, G, NODES, E_nodes = cp.S, cp.G, cp.NODES, cp.E_nodes
nS = len(S)
W_FIT = cfg["coupling"]["window"]

theta = cp.load_theta("main")
dates = theta.index
T = len(dates)
A = cp.build_A(dates, "value_main", "zero")
y, X = cp.design(theta, A)

qs = [q for q in cp.quarter_starts(dates) if q - 1 - W_FIT >= 0]
seg_bounds = list(zip(qs, qs[1:] + [T]))
t_start = qs[0]
a0 = dates.searchsorted(pd.Timestamp(cfg["data"]["analysis_start"]))


def fit(sl, K=None, cols=(0, 1, 2)):
    """cols: 추정에 넣을 항 (0=K_I, 1=K_S, 2=K_E). 빠진 항의 K는 0."""
    yw, Xw = y[sl], X[sl]
    if K is None:
        b, _, ok = cp.within_ols(yw, Xw, cols)
        K = np.zeros(3)
        K[list(cols)] = np.nan_to_num(b)
    else:
        ok = ~np.isnan(yw) & ~np.isnan(Xw).any(axis=2)
    pred = np.einsum("tik,k->ti", np.nan_to_num(Xw), K)
    e = np.where(ok, yw - pred, np.nan)
    omega = np.nanmean(e, axis=0)
    res = [e[ok[:, i], i] - omega[i] for i in range(nS)]
    return dict(K=np.asarray(K, float), omega=omega, res=res, E=e - omega, start=sl.start)


def noise_tools(p):
    """잔차 행렬에서 잡음 방식별 재료를 만든다 (전 기간 적합에만 사용)."""
    E = p["E"]
    full_rows = np.where(~np.isnan(E).any(axis=1))[0]
    with np.errstate(all="ignore"):
        c = np.nanmean(E, axis=1)                                  # 그날의 공통 성분 (종목 평균)
    eta = [E[~np.isnan(E[:, i]), i] - c[~np.isnan(E[:, i])] for i in range(nS)]
    return dict(E=E, rows=full_rows, c=c, eta=eta, start=p["start"])


full_fit = fit(slice(a0, T - 1))
zero_full = fit(slice(a0, T - 1), K=np.zeros(3))
q_fit = {q: fit(slice(q - 1 - W_FIT, q - 1)) for q in qs}
# K_I 항을 뺀 모델: K_S, K_E만 다시 추정
full_fit_noI = fit(slice(a0, T - 1), cols=(1, 2))
q_fit_noI = {q: fit(slice(q - 1 - W_FIT, q - 1), cols=(1, 2)) for q in qs}

thG_obs = theta[G].to_numpy()
thN_obs = theta[NODES].to_numpy()
thS_obs = theta[S].to_numpy()
G_S_idx = [G.index(s) for s in S]
G_rest = [k for k in range(len(G)) if k not in G_S_idx]
E_cols = list(range(nS, len(NODES)))


def params_for(kind, q):
    if kind == "full":
        return full_fit
    if kind == "zero":
        return zero_full
    if kind == "full_noI":
        return full_fit_noI
    if kind == "quarterly_noI":
        return q_fit_noI[q]
    return q_fit[q]


BLOCK = 20


def simulate(kind, noise, reps, reinit, rng):
    """θ̂_S (reps, T, 10). reinit=True 면 분기 시작마다 실제 θ로 되돌림, False 면 첫날만.

    kind 는 'full', 'quarterly', 'zero', 'full_noI', 'quarterly_noI' 또는 '<K>|<잡음 방식>' (K는 full/zero):
      indep  종목마다 따로 잔차 재표집 (기본)
      joint  무작위 날짜 하나를 골라 10개사 잔차를 한꺼번에 (같은 날 종목 간 상관 유지, 날짜는 무작위)
      jblock 20일 연속 구간을 골라 10개사 잔차를 한꺼번에 (종목 간 상관 + 시간 자기상관 유지, 날짜는 무작위)
      common 실제 그날의 공통 성분 c(t) + 종목 고유 성분은 종목마다 따로 재표집 (공통 충격의 실제 시점 유지)
    """
    kind, _, nmode = kind.partition("|")
    nmode = nmode or "indep"
    if nmode != "indep":
        assert kind in ("full", "zero")
        nt = noise_tools(params_for(kind, None))
        blk_start = rng.choice(nt["rows"][:-BLOCK], size=reps)
    out = np.full((reps, T, nS), np.nan)
    th = None
    step_no = 0
    for q, qe in seg_bounds:
        p = params_for(kind, q)
        K, om = p["K"], p["omega"]
        if reinit or th is None:
            th = np.repeat(np.nan_to_num(thS_obs[q])[None, :], reps, axis=0)
        out[:, q] = th
        for t in range(q, qe - 1):
            zr = np.exp(1j * thG_obs[t, G_rest])
            zr_sum = np.nansum(zr)
            nr = np.sum(~np.isnan(zr))
            zS = np.exp(1j * th)
            z_mi = (zr_sum + zS.sum(axis=1, keepdims=True) - zS) / (nr + nS - 1)
            x_I = np.imag(z_mi * np.exp(-1j * th))
            a = np.nan_to_num(A[t])
            aS = a[:, :nS].copy(); np.fill_diagonal(aS, 0.0)
            x_S = np.einsum("ij,rij->ri", aS, np.sin(th[:, None, :] - th[:, :, None]))
            dE = np.sin(thN_obs[t, E_cols][None, None, :] - th[:, :, None])
            x_E = np.einsum("ij,rij->ri", a[:, E_cols], np.nan_to_num(dE))
            step = om + K[0] * x_I + K[1] * x_S + K[2] * x_E
            if noise and nmode == "indep":
                step = step + np.column_stack([rng.choice(p["res"][i], size=reps) for i in range(nS)])
            elif noise and nmode == "joint":
                step = step + nt["E"][rng.choice(nt["rows"], size=reps)]
            elif noise and nmode == "jblock":
                if step_no % BLOCK == 0:
                    blk_start = rng.choice(nt["rows"][:-BLOCK], size=reps)
                e = nt["E"][blk_start + step_no % BLOCK]
                step = step + np.nan_to_num(e)
            elif noise and nmode == "common":
                ct = nt["c"][t - nt["start"]] if 0 <= t - nt["start"] < len(nt["c"]) else np.nan
                idio = np.column_stack([rng.choice(nt["eta"][i], size=reps) for i in range(nS)])
                step = step + np.nan_to_num(ct) + idio
            step_no += 1
            th = cp.wrap(th + step)
            out[:, t + 1] = th
        th = out[:, qe - 1].copy()
    return out


def r_from(th_hat_S, cols):
    """θ̂_S 로 계산한 r. cols='S' 는 S 10개만, 'G' 는 30개(S는 시뮬값, 나머지는 실제)."""
    zS = np.exp(1j * th_hat_S)
    if cols == "S":
        return np.abs(zS.mean(axis=-1))
    zr = np.exp(1j * thG_obs[:, G_rest])
    zr_sum = np.nansum(zr, axis=1); nr = np.sum(~np.isnan(zr), axis=1)
    return np.abs((zr_sum + zS.sum(axis=-1)) / (nr + nS))
