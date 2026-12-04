"""2단계: 위상 θ_i(t)와 오더 파라미터 r(t).

방법 2가지(인과 ecHT / 영위상) × 대역 2가지(main 5~20일, aux 20~60일).
결과: results/phases_<method>_<band>.csv, results/order_parameter.csv, results/phase_validation.json
"""
import json

import numpy as np
import pandas as pd

from common import RES, load_cfg, load_prices, log_returns, order_parameter, phases, rolling_var

cfg = load_cfg()
px = load_prices(cfg)
ret = log_returns(px)
G = cfg["data"]["G"]
extra = [c for c in px.columns if c not in G and not c.startswith("^")]   # E(t) 노드 (AAPL 등)
cols = G + extra

op = {}
val = {}
for band in ("main", "aux"):
    th = {}
    for method in ("causal", "zero"):
        th[method] = phases(ret, cols, cfg["phase"]["bands_days"][band], method, cfg)
        th[method].to_csv(RES / f"phases_{method}_{band}.csv", float_format="%.5f")
        o = order_parameter(th[method][G])
        op[f"r_{method}_{band}"] = o["r"]
        op[f"psi_{method}_{band}"] = o["psi"]
        op[f"N_{method}_{band}"] = o["N"]
    # 인과 위상과 영위상(사후) 위상의 일치도: 위상차 Δ = θ_causal − θ_zero
    a, b = th["causal"][G].to_numpy(), th["zero"][G].to_numpy()
    ok = ~np.isnan(a) & ~np.isnan(b)
    dz = np.exp(1j * (a[ok] - b[ok]))
    m = dz.mean()
    val[band] = dict(n=int(ok.sum()), mean_lag_rad=float(np.angle(m)),
                     # 대역 중심 주기(기하평균)로 환산한 평균 지연 (양수 = 인과 위상이 늦음)
                     mean_lag_days=float(-np.angle(m) / (2 * np.pi) *
                                         np.sqrt(np.prod(cfg["phase"]["bands_days"][band]))),
                     resultant_length=float(np.abs(m)),
                     frac_abs_diff_lt_pi_over_4=float(np.mean(np.abs(np.angle(dz)) < np.pi / 4)))
    rc, rz = op[f"r_causal_{band}"], op[f"r_zero_{band}"]
    val[band]["corr_r_causal_vs_zero"] = float(pd.concat([rc, rz], axis=1).dropna().corr().iloc[0, 1])

op = pd.DataFrame(op)
op["var60_causal_main"] = rolling_var(op["r_causal_main"], cfg["index"]["var_window"])
op["var60_causal_aux"] = rolling_var(op["r_causal_aux"], cfg["index"]["var_window"])
op.to_csv(RES / "order_parameter.csv", float_format="%.6f")
json.dump(val, open(RES / "phase_validation.json", "w"), indent=1)
print(json.dumps(val, indent=1))
print(op.describe().T[["count", "mean", "std", "min", "max"]])
print("first valid r_causal_main:", op["r_causal_main"].first_valid_index())
