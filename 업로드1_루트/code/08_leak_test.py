"""8단계: 미래 정보 누수 시험.

기준일 T0 이후의 수익률을 (a) 지우거나 (b) 잡음으로 바꿔도, T0까지의 인과 위상·r·Var60·경보가
원래 계산과 정확히 같은지 확인한다. 영위상(그림용) r은 같은 조작에 바뀌어야 정상(시험의 민감도 확인).
결과: results/leak_test.json
"""
import json

import numpy as np
import pandas as pd

from common import RES, alarms, load_cfg, load_prices, log_returns, order_parameter, phases, rolling_var

cfg = load_cfg()
G = cfg["data"]["G"]
ret = log_returns(load_prices(cfg))[G]
band = cfg["phase"]["bands_days"]["main"]
L, q = cfg["alarm"]["lookback_days"], cfg["alarm"]["quantile"]


def pipeline(rt, method="causal"):
    r = order_parameter(phases(rt, G, band, method, cfg))["r"]
    v = rolling_var(r, cfg["index"]["var_window"])
    v30 = rolling_var(r, 30)                          # 보고서 지수 Var30[r]
    return dict(r=r, var60=v, var30=v30, alarm_r=alarms(r, L, q, L), alarm_var60=alarms(v, L, q, L),
                alarm_var30=alarms(v30, L, q, L))


base = pipeline(ret)
base_zero = order_parameter(phases(ret, G, band, "zero", cfg))["r"]
rng = np.random.default_rng(cfg["meta"]["random_seed"])
out = []
for t0 in ["2018-03-12", "2020-02-19", "2022-01-03", "2024-07-10", "2026-02-25"]:
    T0 = pd.Timestamp(t0)
    for how in ("truncate", "noise"):
        rt = ret.copy()
        if how == "truncate":
            rt = rt.loc[:T0]
        else:
            m = rt.index > T0
            rt.loc[m] = rng.normal(0, 0.05, size=rt.loc[m].shape)
        alt = pipeline(rt)
        row = dict(T0=t0, how=how)
        for k in base:
            a, b = base[k].loc[:T0], alt[k].loc[:T0]
            same_nan = bool((a.isna() == b.isna()).all())
            row[f"{k}_max_abs_diff"] = float(np.nanmax(np.abs(a - b))) if a.notna().any() else 0.0
            row[f"{k}_nan_pattern_same"] = same_nan
        if how == "noise":
            z = order_parameter(phases(rt, G, band, "zero", cfg))["r"].loc[:T0]
            row["zero_phase_r_max_abs_diff (should be >0)"] = float(np.nanmax(np.abs(z - base_zero.loc[:T0])))
        out.append(row)
        print(row)
ok = all(r[k] == 0.0 for r in out for k in r if k.endswith("_max_abs_diff") and not k.startswith("zero")) and \
    all(r[k] for r in out for k in r if k.endswith("_nan_pattern_same"))
json.dump(dict(passed=bool(ok), cases=out), open(RES / "leak_test.json", "w"), indent=1)
print("PASSED" if ok else "FAILED")
