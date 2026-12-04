"""12단계: 보고서 2장용 그림·표 (분석을 다시 돌리지 않음).

읽는 파일: results/events.csv, results/var30_study.json, results/order_parameter.csv, data/prices_adjclose.csv
- figures/rep_definition.pdf : E7의 랠리·붕괴 정의(위)와 V(t)=Var30[r]·경보 규칙(아래)
- report/events30_table.tex  : 사건 표 (저점일·랠리 확인일·상승률 추가)
- report/compare30_table.tex : Var30[r] 두 행(5-20일, 20-60일)만
V(t)와 경보 기준선은 common.rolling_var / common.alarms 와 같은 식으로 order_parameter.csv에서 다시 계산한다.
10_var30_assets.py를 다시 실행하면 위 두 표가 덮어쓰이므로 그 뒤에 이 스크립트를 실행한다.
"""
import json

import numpy as np
import pandas as pd

from common import (C_BAND, C_BLUE, C_INK, C_INK2, C_ORANGE, FIG, RES, ROOT, alarms, load_cfg, load_prices,
                    rolling_var, setup_matplotlib)

cfg = load_cfg()
L, Q = cfg["alarm"]["lookback_days"], cfg["alarm"]["quantile"]
REP = ROOT / "report"
ev = pd.read_csv(RES / "events.csv", parse_dates=["trough_date", "rally_confirm_date", "peak_date",
                                                   "crash_confirm_date"]).set_index("event")
v30 = json.load(open(RES / "var30_study.json", encoding="utf8"))
op = pd.read_csv(RES / "order_parameter.csv", index_col=0, parse_dates=True)
V = rolling_var(op["r_causal_main"], 30)
A = alarms(V, L, Q, L)
thr = V.shift(1).rolling(L, min_periods=L).quantile(Q)
dates = op.index


def p3(x):
    return "0.001 미만" if x < 0.001 else f"{x:.3f}"


# ---- 표 2: 사건 ----
lines = [r"\begin{tabular}{@{}c c c c c r r c@{}}\toprule",
         r"사건 & 저점일 $b$ & 랠리 확인 $\tau^R$ & 고점 $t_e$ & 붕괴 확인 $c$ & 상승률 & 최대 낙폭 & $V$ 첫 경보 \\ \midrule"]
for e, row in ev.iterrows():
    f = v30["per_event"][e]["first"]
    fa = "판정 불가" if f is None else ("없음" if f == 0 else f"$t_e-{f}$")
    lines.append(f"{e} & {row['trough_date']:%Y-%m-%d} & {row['rally_confirm_date']:%Y-%m-%d} & "
                 f"{row['peak_date']:%Y-%m-%d} & {row['crash_confirm_date']:%Y-%m-%d} & "
                 f"{100*row['rally_gain']:.0f}\\% & {100*row['max_drawdown_until_next_rally']:.0f}\\% & {fa} \\\\")
lines.append(r"\bottomrule\end{tabular}")
(REP / "events30_table.tex").write_text("\n".join(lines), encoding="utf8")

# ---- 표 3: Var30 두 행 ----
def row(lab, s):
    o, n, p = s["observed"], s["null_mean"], s["p_values"]
    return (f"{lab} & {o['pre_window']:.4f} / {n['pre_window']:.4f} & {p3(p['pre_window'])} & "
            f"{o['post_window']:.4f} / {n['post_window']:.4f} & {p3(p['post_window'])} \\\\")
lines = [r"\begin{tabular}{@{}l c c c c@{}}\toprule",
         r" & \multicolumn{2}{c}{붕괴 전 $k\in[-20,-1]$} & \multicolumn{2}{c}{붕괴 후 $k\in[0,20]$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"$V=\Var_{30}[r]$의 위상 대역 & $T_{\mathrm{obs}}$ / $\overline{T}_{\mathrm{null}}$ & $p$ & $T_{\mathrm{obs}}$ / $\overline{T}_{\mathrm{null}}$ & $p$ \\ \midrule",
         row("5--20거래일", v30["results"]["main"]), row("20--60거래일", v30["results"]["aux"]),
         r"\bottomrule\end{tabular}"]
(REP / "compare30_table.tex").write_text("\n".join(lines), encoding="utf8")

# ---- 그림: E7 정의 ----
plt = setup_matplotlib()
import matplotlib.dates as mdates

e = ev.loc["E7"]
sox = load_prices(cfg)["^SOX"]
a_, b_ = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-09-30")
s = sox.loc[a_:b_]
te, c, tR, b = e["peak_date"], e["crash_confirm_date"], e["rally_confirm_date"], e["trough_date"]
m, M = sox.loc[b], sox.loc[te]
pos_te = dates.get_loc(te)
w0, w1 = dates[pos_te - 60], dates[pos_te - 1]

fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1], hspace=0.12))
ax[0].plot(s.index, s, color=C_INK, lw=1.1)
ax[0].hlines(1.3 * m, b, tR, color=C_BLUE, lw=1.0, ls="--")
ax[0].hlines(0.85 * M, te, c, color=C_ORANGE, lw=1.0, ls="--")
ax[0].plot([b], [m], "o", color=C_BLUE, ms=6)
ax[0].plot([te], [M], "o", color=C_ORANGE, ms=6)
ax[0].plot([tR], [sox.loc[tR]], "s", color=C_BLUE, ms=5)
ax[0].plot([c], [sox.loc[c]], "s", color=C_ORANGE, ms=5)
kw = dict(textcoords="offset points", fontsize=8)
ax[0].annotate("저점 $b$,  $m=P(b)$", (b, m), xytext=(9, -2), va="center", color=C_INK, **kw)
ax[0].annotate("$1.3\\,m$", (b, 1.3 * m), xytext=(-5, 0), ha="right", va="center", color=C_BLUE, **kw)
ax[0].annotate("랠리 확인 $\\tau^R$:  $P\\geq1.3m$", (tR, sox.loc[tR]), xytext=(-8, 9), ha="right", color=C_BLUE, **kw)
ax[0].annotate("고점 $t_e$,  $M=P(t_e)$", (te, M), xytext=(9, -3), va="center", color=C_INK, **kw)
ax[0].annotate("$0.85\\,M$", (te, 0.85 * M), xytext=(-5, 0), ha="right", va="center", color=C_ORANGE, **kw)
ax[0].annotate("붕괴 확인 $c$:  $P\\leq0.85M$", (c, sox.loc[c]), xytext=(-6, -22), ha="right", color=C_ORANGE, **kw)
ax[0].set_ylim(s.min() * 0.95, s.max() * 1.05)
ax[0].set_ylabel("\\tk{SOX} $P(t)$".replace("\\tk{SOX}", "SOX"))
vv, tt, aa = V.loc[a_:b_], thr.loc[a_:b_], A.loc[a_:b_]
ax[1].axvspan(w0, w1, color=C_BAND, alpha=0.6, lw=0, label="적중 판정 창 $[t_e-60,\\,t_e-1]$")
ax[1].plot(vv.index, vv, color=C_BLUE, lw=1.4, label="$V(t)=\\mathrm{Var}_{30}[r](t)$")
ax[1].plot(tt.index, tt, color=C_INK2, lw=1.0, ls=":", label="$Q_{0.9}(t)$: 직전 252거래일의 90% 분위수")
on = aa.index[aa == 1]
ax[1].scatter(on, np.full(len(on), vv.max() * 1.06), marker="|", s=50, color=C_ORANGE, lw=1.0,
              label="경보일 $A(t)=1$")
ax[1].set_ylim(top=vv.max() * 1.14)
ax[1].set_ylabel("$V(t)$")
ax[1].legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.9)
for k in range(2):
    ax[k].axvline(te, color=C_ORANGE, lw=0.9, ls="--")
    ax[k].axvline(c, color=C_ORANGE, lw=0.7, ls=":")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.align_ylabels()
fig.savefig(FIG / "rep_definition.pdf")
fig.savefig(FIG / "rep_definition.png")
print("E7:", dict(b=b.date(), tR=tR.date(), te=te.date(), c=c.date(), window=(w0.date(), w1.date()),
                  first_alarm_in_window=str(on[(on >= w0) & (on <= w1)].min().date()) if len(on) else None))
print("first defined A(t):", A.first_valid_index().date(), " first defined V(t):", V.first_valid_index().date())
