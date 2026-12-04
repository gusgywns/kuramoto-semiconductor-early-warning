"""10단계: 보고서용 Var30[r] 결과·표·그림.

창 길이 30일은 10·20·30·40·60일 비교(09_explore_var_window.py) 뒤 저자가 정했다.
사건 연구 함수는 09번과 같은 것을 쓴다(난수 순서도 같음 → 09번의 var30 결과와 동일).
결과: results/var30_study.json, report/numbers30.tex, report/events30_table.tex, report/compare30_table.tex,
      figures/rep_phase.pdf, rep_circle.pdf, rep_network.pdf, rep_overview.pdf, rep_eventavg.pdf
"""
import importlib.util
import json

import numpy as np
import pandas as pd
from scipy import signal

from common import (C_AQUA, C_BAND, C_BLUE, C_GRID, C_INK, C_INK2, C_ORANGE, FIG, RES, ROOT, alarms,
                    bandpass_sos, load_cfg, load_prices, log_returns, rolling_var, setup_matplotlib)

W = 30
cfg = load_cfg()
L = cfg["alarm"]["lookback_days"]
REP = ROOT / "report"


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = load_module("ex", "09_explore_var_window.py")     # 사건 연구 함수 (실행 시 09번 결과도 같은 값으로 다시 저장됨)
op, ev, dates, pos, lags = ex.op, ex.ev, ex.dates, ex.pos, ex.lags

res = {}
for band in ("main", "aux"):
    r = op[f"r_causal_{band}"]
    rng = np.random.default_rng(cfg["meta"]["random_seed"])
    ex.study(r, rng)
    res[band] = ex.study(rolling_var(r, W), rng)
s30, s30a = res["main"], res["aux"]
old = json.load(open(RES / "event_study.json", encoding="utf8"))["studies"]
sr, sra = old["r_causal_main"], old["r_causal_aux"]

x30 = rolling_var(op["r_causal_main"], W)
al30 = alarms(x30, L, cfg["alarm"]["quantile"], L)
thr30 = x30.shift(1).rolling(L, min_periods=L).quantile(cfg["alarm"]["quantile"])

# 사건별: 첫 경보(고점 전 일수), 고점 당일 백분위
per = {}
for e, row in ev.iterrows():
    c = pos[row["peak_date"]]
    pre = al30.iloc[c - 60:c]
    if pre.isna().any():
        per[e] = dict(first=None)
        continue
    on = np.where(pre.to_numpy() == 1)[0]
    per[e] = dict(first=int(60 - on[0]) if len(on) else 0)

clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
json.dump(dict(window=W, note="창 길이 30일은 10~60일 비교 후 저자가 정함", results=clean, per_event=per),
          open(RES / "var30_study.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)


def p3(x):
    return "0.001 미만" if x < 0.001 else f"{x:.3f}"


h = s30["alarm_hits"]["lead"]
mac = {
    "vtpre": f"{s30['observed']['pre_window']:.4f}", "vtprenull": f"{s30['null_mean']['pre_window']:.4f}",
    "vtppre": p3(s30["p_values"]["pre_window"]), "vtppost": p3(s30["p_values"]["post_window"]),
    "vtup": f"{s30['up_pct']:.0f}", "vtupnoE": f"{s30['up_pct_without_E3']:.0f}",
    "vthit": str(h["n_hit"]), "vtn": str(h["n_evaluable"]), "vtrate": f"{100*h['random_rate']:.0f}",
    "vthitp": p3(h["binom_p"]), "vtprec": f"{100*s30['precision']:.0f}", "vtbase": f"{100*s30['base']:.0f}",
    "vtlift": f"{s30['lift']:.1f}", "vtshiftp": p3(s30["circular_shift_p"]), "vtnalarm": str(s30["n_alarm_days"]),
    "vtauxppre": p3(s30a["p_values"]["pre_window"]), "vtauxlift": f"{s30a['lift']:.1f}",
}
with open(REP / "numbers30.tex", "w", encoding="utf8") as fh:
    fh.write("% 자동 생성: code/10_var30_assets.py\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# 표: 사건 (고점, 확인일, 최대 낙폭, Var30 첫 경보)
lines = [r"\begin{tabular}{@{}c c c r c@{}}\toprule",
         r"사건 & 고점(사건일) & $-15\%$ 확인일 & 최대 낙폭 & $\Var_{30}[r]$ 첫 경보 \\ \midrule"]
for e, row in ev.iterrows():
    f = per[e]["first"]
    fa = "판정 불가" if f is None else ("없음" if f == 0 else f"고점 {f}거래일 전")
    lines.append(f"{e} & {row['peak_date']:%Y-%m-%d} & {row['crash_confirm_date']} & "
                 f"{100*row['max_drawdown_until_next_rally']:.0f}\\% & {fa} \\\\")
lines.append(r"\bottomrule\end{tabular}")
(REP / "events30_table.tex").write_text("\n".join(lines), encoding="utf8")

# 표: 사건 평균 대 무작위 (Var30, r × 대역 2개)
def row(lab, s, d):
    return (f"{lab} & {s['observed']['pre_window']:.{d}f} / {s['null_mean']['pre_window']:.{d}f} & "
            f"{p3(s['p_values']['pre_window'])} & {s['observed']['post_window']:.{d}f} / "
            f"{s['null_mean']['post_window']:.{d}f} & {p3(s['p_values']['post_window'])} \\\\")
lines = [r"\begin{tabular}{@{}l c c c c@{}}\toprule",
         r" & \multicolumn{2}{c}{붕괴 전 $[-20,-1]$} & \multicolumn{2}{c}{붕괴 후 $[0,20]$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"지수, 대역 & 사건 / 무작위 & $p$ & 사건 / 무작위 & $p$ \\ \midrule",
         row(r"$\Var_{30}[r]$, 5--20일", s30, 4), row(r"$r$, 5--20일", sr, 3),
         row(r"$\Var_{30}[r]$, 20--60일", s30a, 4), row(r"$r$, 20--60일", sra, 3),
         r"\bottomrule\end{tabular}"]
(REP / "compare30_table.tex").write_text("\n".join(lines), encoding="utf8")
print(json.dumps(mac, ensure_ascii=False, indent=0))
print(per)

# ===================== 그림 =====================
plt = setup_matplotlib()
import matplotlib.dates as mdates
from matplotlib.patches import FancyArrowPatch

A0 = pd.Timestamp(cfg["data"]["analysis_start"])
cS, cE = C_BLUE, C_ORANGE


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# 그림 A: 위상 추출 예시 (AMAT)
px = load_prices(cfg)
ret = log_returns(px)
sos = bandpass_sos(cfg["phase"]["bands_days"]["main"], cfg["phase"]["filter"]["order"])
xa = ret["AMAT"].dropna()
xf = pd.Series(signal.sosfiltfilt(sos, xa.to_numpy()), index=xa.index)
za = signal.hilbert(xf.to_numpy())
thz = pd.Series(np.angle(za), index=xa.index)
env = pd.Series(np.abs(za), index=xa.index)
thc = pd.read_csv(RES / "phases_causal_main.csv", index_col=0, parse_dates=True)["AMAT"]
a_, b_ = "2024-01-02", "2024-06-28"
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True, gridspec_kw=dict(hspace=0.38))
ax[0].plot(xa.loc[a_:b_].index, xa.loc[a_:b_], color=C_INK2, lw=0.7, alpha=0.6, label="로그수익률")
ax[0].plot(xf.loc[a_:b_].index, xf.loc[a_:b_], color=C_BLUE, lw=1.5, label="대역통과 신호 $x(t)$ (5–20거래일)")
ax[0].plot(env.loc[a_:b_].index, env.loc[a_:b_], color=C_ORANGE, lw=1.0, ls="--", label="진폭 $A(t)$")
ax[0].set_ylabel("일간 로그수익률")
ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5, borderaxespad=0.2)
ax[1].plot(thz.loc[a_:b_].index, thz.loc[a_:b_], color=C_INK2, lw=0.9, ls=":", label="위상 (전 구간 Hilbert, 그림용)")
ax[1].plot(thc.loc[a_:b_].index, thc.loc[a_:b_], color=C_BLUE, lw=0, marker="o", ms=2.2,
           label="인과적 위상 $\\theta(t)$ (ecHT, $t$까지의 데이터만)")
ax[1].set_ylabel("위상 $\\theta$ (rad)")
ax[1].set_yticks([-np.pi, 0, np.pi], ["$-\\pi$", "0", "$\\pi$"])
ax[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, borderaxespad=0.2)
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.align_ylabels()
save(fig, "rep_phase")

# 그림 B: 단위원 위의 위상과 오더 파라미터 (r 낮은 날 / 높은 날, 2024년)
th = pd.read_csv(RES / "phases_causal_main.csv", index_col=0, parse_dates=True)
G, S = cfg["data"]["G"], cfg["data"]["S"]
rr = op["r_causal_main"].loc["2024-01-01":"2024-12-31"]
days = [rr.idxmin(), rr.idxmax()]
fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
for axx, d in zip(axs, days):
    t = np.linspace(0, 2 * np.pi, 200)
    axx.plot(np.cos(t), np.sin(t), color=C_GRID, lw=1.0)
    vals = th.loc[d, G].dropna()
    for tk, v in vals.items():
        col = cS if tk in S else C_INK2
        axx.plot(np.cos(v), np.sin(v), "o", ms=5 if tk in S else 3.5, color=col, alpha=0.9 if tk in S else 0.6)
    z = np.exp(1j * vals.to_numpy()).mean()
    axx.add_patch(FancyArrowPatch((0, 0), (z.real, z.imag), arrowstyle="-|>", mutation_scale=12,
                                  color=C_ORANGE, lw=2))
    axx.set_title(f"{d:%Y-%m-%d}   $r$ = {abs(z):.2f}", fontsize=9)
    axx.set_xlim(-1.2, 1.2); axx.set_ylim(-1.2, 1.2); axx.set_aspect("equal")
    axx.axis("off")
fig.text(0.5, 0.02, "점: 각 종목의 위상 $e^{i\\theta_j}$ (파랑: 분석 대상 $S$, 회색: 나머지 $G$)   화살표: $r e^{i\\psi}$",
         ha="center", fontsize=8)
save(fig, "rep_circle")

# 그림 C: 거래처 연결망 (2017-01 ~ 2026-11 일평균 a_ij)
cp = load_module("cp", "05_coupling.py")
A = cp.build_A(dates, "value_main", "zero")
m0 = dates.searchsorted(A0)
Abar = np.nanmean(A[m0:], axis=0)            # (S, NODES)
tiers = {"ICHR": (0, 3.3), "UCTT": (0, 2.4), "AEIS": (0, 1.5), "FORM": (0, 0.3),
         "ASML": (1.3, 4.0), "AMAT": (1.3, 3.0), "LRCX": (1.3, 1.8), "AMKR": (1.3, 0.0),
         "INTC": (2.6, 2.6), "MU": (2.6, 1.4), "QCOM": (2.6, 0.0), "NVDA": (2.6, 3.8), "AAPL": (3.9, 0.7)}
edges = [(s, n, Abar[i, j]) for i, s in enumerate(cp.S) for j, n in enumerate(cp.NODES)
         if Abar[i, j] >= 0.005 and s in tiers and n in tiers]
used = {s for s, n, w in edges} | {n for s, n, w in edges}
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for s, n, w in edges:
    (x0, y0), (x1, y1) = tiers[s], tiers[n]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, shrinkA=9, shrinkB=9,
                                 lw=0.5 + 9 * w, color=C_INK2, alpha=0.45))
    t = 0.3                                              # 숫자는 출발점 쪽 30% 지점
    ax.text(x0 + t * (x1 - x0), y0 + t * (y1 - y0), f"{w:.2f}", fontsize=6.8, color=C_INK, ha="center",
            va="center", bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
for n, (x, y) in tiers.items():
    if n not in used:
        continue
    col = cS if n in S else cE
    ax.plot(x, y, "o", ms=9, color=col, mec="white", mew=1.2, zorder=6)
    below = n in ("MU", "QCOM", "AMKR", "FORM")
    ax.text(x, y - 0.27 if below else y + 0.27, n, ha="center", va="top" if below else "bottom", fontsize=7.5,
            color=C_INK, style="italic", zorder=6)
for k, lab in zip((0, 1.3, 2.6, 3.9), ["장비 부품·테스트", "장비·후공정", "칩", "완제품"]):
    ax.text(k, -1.15, lab, ha="center", fontsize=8.5, color=C_INK2, fontweight="bold")
ax.set_xlim(-0.5, 4.4); ax.set_ylim(-1.9, 4.6); ax.axis("off")
ax.plot([], [], "o", color=cS, ms=7, label="분석 대상 $S$ (방정식을 추정)")
ax.plot([], [], "o", color=cE, ms=7, label="$S$ 밖 나스닥 고객 $E$ (외생 입력)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=7.5, ncol=2)
save(fig, "rep_network")

# 그림 D: 전체 흐름 (SOX / r / Var30 + 경보)
sox = px["^SOX"].loc[A0:]
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[0.9, 0.9, 1.3], hspace=0.42))
axs[0].plot(sox.index, sox, color=C_INK, lw=1.0)
axs[0].set_yscale("log"); axs[0].set_ylabel("\\^{}SOX (로그 눈금)".replace("\\^{}", "^"))
rc = op["r_causal_main"].loc[A0:].rolling(20).mean()
axs[1].plot(rc.index, rc, color=C_BLUE, lw=1.2)
axs[1].set_ylabel("$r$ (20일 이동평균)")
x = x30.loc[A0:]
axs[2].plot(x.index, x, color=C_BLUE, lw=1.2, label="$\\mathrm{Var}_{30}[r]$")
axs[2].plot(thr30.loc[A0:].index, thr30.loc[A0:], color=C_INK2, lw=0.9, ls=":", label="경보 기준선 (직전 252거래일의 90백분위수)")
on = al30.loc[A0:].index[al30.loc[A0:] == 1]
axs[2].scatter(on, np.full(len(on), x.max() * 1.05), marker="|", s=40, color=C_ORANGE, lw=0.8, label="경보일")
axs[2].set_ylim(top=x.max() * 1.1)
axs[2].set_ylabel("$\\mathrm{Var}_{30}[r]$")
axs[2].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5, borderaxespad=0.2)
for e, row in ev.iterrows():
    for k in range(3):
        axs[k].axvline(row["peak_date"], color=C_ORANGE, lw=0.8, ls="--")
    axs[0].annotate(e, (row["peak_date"], row["peak_px"]), xytext=(2, 4), textcoords="offset points",
                    fontsize=7.5, color=C_INK2)
axs[2].xaxis.set_major_locator(mdates.YearLocator())
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.align_ylabels()
save(fig, "rep_overview")

# 그림 E: 사건 평균 대 무작위 날짜 (Var30, r)
old_r = load_module("ex2", "09_explore_var_window.py")  # 같은 함수로 r 곡선을 다시 계산 (그림 전용)
rng = np.random.default_rng(cfg["meta"]["random_seed"])
st_r = old_r.study(op["r_causal_main"], rng)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
for axx, st, lab in [(axs[0], res["main"], "$\\mathrm{Var}_{30}[r]$"), (axs[1], st_r, "$r$")]:
    axx.fill_between(lags, st["_band"][0], st["_band"][2], color=C_BAND, alpha=.7, lw=0, label="무작위 날짜 95% 범위")
    axx.plot(lags, st["_band"][1], color=C_INK2, lw=0.9, ls=":", label="무작위 날짜 중앙값")
    axx.plot(lags, st["_curve"], color=C_BLUE, lw=1.8, label="사건 9건 평균")
    axx.axvline(0, color=C_ORANGE, lw=0.9, ls="--")
    axx.axvspan(-20, -1, color=C_ORANGE, alpha=.08, lw=0)
    axx.set_title(lab, fontsize=9.5)
    axx.set_xlabel("고점(사건일) 기준 거래일")
    axx.set_xticks([-60, -40, -20, 0, 20, 40, 60])
axs[0].legend(loc="lower left", fontsize=7)
fig.tight_layout()
save(fig, "rep_eventavg")
print("figures saved")
