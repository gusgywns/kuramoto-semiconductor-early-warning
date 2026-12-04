"""17단계: SOX(허브)를 식 (5)에 넣어 star형 결합을 직접 추정한다.

S 10개사, 전 기간(2017-01 ~), 종목별 상수항(ω_i)을 빼는 within 추정 (05_coupling.within_ols 와 같은 방법).
  (A) 지연 결합 (Kuramoto 형태): Δθ_i(t) = ω_i + K_H sin(θ_SOX(t) − θ_i(t)) [+ 기존 K_I, K_S, K_E 항]
  (B) 같은 날 공통 구동:        Δθ_i(t) = ω_i + c · ΔΘ_SOX(t)        (ΔΘ_SOX = SOX 위상의 같은 날 변화)
각 모형이 Δθ 분산을 얼마나 설명하는지(R²)와 블록 부트스트랩 95% 구간을 본다.
결과: results/hub_coupling.json
"""
import importlib.util
import json

import numpy as np
import pandas as pd

from common import RES, ROOT, load_cfg, load_prices, log_returns, phases

spec = importlib.util.spec_from_file_location("cp", ROOT / "code" / "05_coupling.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

cfg = load_cfg()
S = cp.S
theta = cp.load_theta("main")
dates = theta.index
px = load_prices(cfg)
ret = log_returns(px).reindex(dates)
th_sox = phases(ret[["^SOX"]], ["^SOX"], cfg["phase"]["bands_days"]["main"], "causal", cfg)["^SOX"].to_numpy()

A = cp.build_A(dates, "value_main", "zero")
y, X = cp.design(theta, A)                                   # X[..., 0..2] = K_I, K_S, K_E 항
thS = theta[S].to_numpy()
x_hub = np.sin(th_sox[:, None] - thS)                        # sin(θ_SOX − θ_i)
d_sox = np.full(len(dates), np.nan)
d_sox[:-1] = cp.wrap(th_sox[1:] - th_sox[:-1])               # 같은 날(t→t+1) SOX 위상 변화
x_same = np.repeat(d_sox[:, None], len(S), axis=1)

a0 = dates.searchsorted(pd.Timestamp(cfg["data"]["analysis_start"]))
sl = slice(a0, len(dates) - 1)
rng = np.random.default_rng(cfg["meta"]["random_seed"])


def r2_within(yw, Xw):
    beta, rss, ok = cp.within_ols(yw, Xw, tuple(range(Xw.shape[2])))
    yd = np.where(ok, yw, np.nan)
    yd = yd - np.nanmean(yd, axis=0, keepdims=True)
    return beta, 1 - rss / np.nansum(yd[ok] ** 2)


def boot(yw, Xw, B=500, block=20):
    n = len(yw); nb = int(np.ceil(n / block))
    out = []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out.append(cp.within_ols(yw[idx], Xw[idx], tuple(range(Xw.shape[2])))[0])
    return np.nanquantile(np.array(out), [0.025, 0.975], axis=0)


models = {
    "eq5 (K_I,K_S,K_E)": X[sl],
    "hub only (K_H)": x_hub[sl][:, :, None],
    "eq5 + hub": np.concatenate([X[sl], x_hub[sl][:, :, None]], axis=2),
    "same-day SOX drive (c)": x_same[sl][:, :, None],
}
labels = {"eq5 (K_I,K_S,K_E)": ["K_I", "K_S", "K_E"], "hub only (K_H)": ["K_H"],
          "eq5 + hub": ["K_I", "K_S", "K_E", "K_H"], "same-day SOX drive (c)": ["c"]}
out = {}
for nm, Xw in models.items():
    yw = y[sl].copy()
    yw[np.isnan(Xw).any(axis=2)] = np.nan
    beta, r2 = r2_within(yw, Xw)
    lo, hi = boot(yw, Xw)
    out[nm] = dict(R2=float(r2), coef={k: [float(b), float(l), float(h)] for k, b, l, h in zip(labels[nm], beta, lo, hi)})
    print(f"{nm:24s} R² {100*r2:6.2f}%  " + "  ".join(f"{k}={b:+.4f} [{l:+.4f},{h:+.4f}]"
                                                    for k, b, l, h in zip(labels[nm], beta, lo, hi)))
json.dump(out, open(RES / "hub_coupling.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
