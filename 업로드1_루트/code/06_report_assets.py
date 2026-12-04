"""6단계: 결과 파일 → 보고서용 LaTeX 조각 (report/numbers.tex, report/*_table.tex).

보고서 본문의 숫자는 모두 여기서 생성된 매크로·표를 통해 들어간다(손으로 옮겨 적지 않음).
"""
import json

import numpy as np
import pandas as pd

from common import RES, ROOT, load_cfg

cfg = load_cfg()
REP = ROOT / "report"
es = json.load(open(RES / "event_study.json", encoding="utf8"))
lb = {k: json.load(open(RES / f"event_study_lb{k}.json", encoding="utf8")) for k in (125, 500)}
pv = json.load(open(RES / "phase_validation.json"))
cs = json.load(open(RES / "coupling_summary.json"))
ev = pd.read_csv(RES / "events.csv")
tab = pd.read_csv(ROOT / "data" / "aij_table.csv")
rev = pd.read_csv(ROOT / "data" / "aij_review.csv")


def f(x, d=2):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def p(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


st = es["studies"]
m = st["r_causal_main"]
v = st["var60_causal_main"]
macros = {
    "lagdays": f(pv["main"]["mean_lag_days"], 1),
    "rcorr": f(pv["main"]["corr_r_causal_vs_zero"], 2),
    "nevents": str(len(ev)),
    "rpre": f(m["observed"]["pre_window"], 3), "rprenull": f(m["null_mean"]["pre_window"], 3),
    "ppre": p(m["p_values"]["pre_window"]),
    "rpost": f(m["observed"]["post_window"], 3), "rpostnull": f(m["null_mean"]["post_window"], 3),
    "ppost": p(m["p_values"]["post_window"]),
    "rrally": f(m["observed"]["rally_window"], 3), "prally": p(m["p_values"]["rally_window"]),
    "vprecision": f(100 * v["frac_alarm_days_within_60d_before_event"], 0),
    "vbase": f(100 * v["frac_days_within_60d_before_event"], 0),
    "rprecision": f(100 * m["frac_alarm_days_within_60d_before_event"], 0),
    "rbase": f(100 * m["frac_days_within_60d_before_event"], 0),
    "vppre": p(v["p_values"]["pre_window"]), "vppost": p(v["p_values"]["post_window"]),
    "rleadrate": f(100 * m["alarm_hits"]["lead"]["random_rate"], 0),
    "aijfilings": "439",   # edgar_tools.list_filings 로 센 10-K·10-Q 전체(2016-01-01~2026-11-17, 정정공시 포함)
    "aijfilingsrows": str(rev.groupby(["supplier", "form", "filing_date"]).ngroups),
    "aijrawrows": str(len(rev)),
}
vd = json.load(open(RES / "var60_detail.json", encoding="utf8"))
macros.update({
    "vpre": f(v["observed"]["pre_window"], 4), "vprenull": f(v["null_mean"]["pre_window"], 4),
    "vpost": f(v["observed"]["post_window"], 4), "vpostnull": f(v["null_mean"]["post_window"], 4),
    "vprally": p(v["p_values"]["rally_window"]),
    "vlift": f(vd["lift"], 1),
    "vshiftp": p(vd["exploratory_circular_shift_var60_causal_main"]["p"]),
    "rshiftp": p(vd["exploratory_circular_shift_r_causal_main"]["p"]),
    "vleadhit": str(v["alarm_hits"]["lead"]["n_hit"]), "vleadn": str(v["alarm_hits"]["lead"]["n_evaluable"]),
    "vleadrate": f(100 * v["alarm_hits"]["lead"]["random_rate"], 0),
    "vleadp": p(v["alarm_hits"]["lead"]["binom_p"]),
    "rleadhit": str(m["alarm_hits"]["lead"]["n_hit"]), "rleadn": str(m["alarm_hits"]["lead"]["n_evaluable"]),
    "nalarmv": str(v["n_alarm_days"]),
})
pre_ex = np.mean([x["pre_window"] for e, x in v["per_event"].items() if e != "E3"])
rally_gt = sum(x["pre_window"] > x["rally_window"] for x in v["per_event"].values())
va = st["var60_causal_aux"]
lk = json.load(open(RES / "leak_test.json"))
macros.update({
    "vrally": f(v["observed"]["rally_window"], 4),
    "vpreexEthree": f(pre_ex, 4), "vupexEthree": f(100 * (pre_ex / v["null_mean"]["pre_window"] - 1), 0),
    "vup": f(100 * (v["observed"]["pre_window"] / v["null_mean"]["pre_window"] - 1), 0),
    "vrallygt": str(rally_gt),
    "rpreLow": p(1 - m["p_values"]["pre_window"]),
    "leakcases": str(len(lk["cases"])), "leakpassed": "통과" if lk["passed"] else "실패",
    "vauxprec": f(100 * va["frac_alarm_days_within_60d_before_event"], 0),
    "vauxbase": f(100 * va["frac_days_within_60d_before_event"], 0),
})
for L_ in (125, 500):
    s_ = lb[L_]["studies"]["var60_causal_main"]
    h_ = s_["alarm_hits"]["lead"]
    nm = {125: "A", 500: "B"}[L_]
    macros.update({
        f"vprec{nm}": f(100 * s_["frac_alarm_days_within_60d_before_event"], 0),
        f"vbase{nm}": f(100 * s_["frac_days_within_60d_before_event"], 0),
        f"vlift{nm}": f(s_["frac_alarm_days_within_60d_before_event"] / s_["frac_days_within_60d_before_event"], 1),
        f"vhit{nm}": f"{h_['n_hit']}/{h_['n_evaluable']}", f"vrate{nm}": f(100 * h_["random_rate"], 0),
        f"vhitp{nm}": p(h_["binom_p"]),
    })
fs = cs["main"]
macros.update({
    "KIfull": f(fs["full_sample"]["K_I"], 3), "KSfull": f(fs["full_sample"]["K_S"], 3),
    "KEfull": f(fs["full_sample"]["K_E"], 3),
    "KIlo": f(fs["full_sample_ci"]["K_I"][0], 3), "KIhi": f(fs["full_sample_ci"]["K_I"][1], 3),
    "KSlo": f(fs["full_sample_ci"]["K_S"][0], 3), "KShi": f(fs["full_sample_ci"]["K_S"][1], 3),
    "KElo": f(fs["full_sample_ci"]["K_E"][0], 3), "KEhi": f(fs["full_sample_ci"]["K_E"][1], 3),
    "KSshufmean": f(fs["full_sample_shuffle"]["K_S_mean"], 3), "KSshufp": p(fs["full_sample_shuffle"]["K_S_p"]),
    "KEshufmean": f(fs["full_sample_shuffle"]["K_E_mean"], 3), "KEshufp": p(fs["full_sample_shuffle"]["K_E_p"]),
    "KSrev": f(fs["full_sample_reverse_K_S"], 3),
    "residE": (lambda z: "0.01\\% 미만" if abs(z) < 0.01 else f"{z:.2f}\\%")(100 * fs["full_sample_resid_var_reduction_E"]),
    "residEamkr": (lambda z: "0.01\\% 미만" if abs(z) < 0.01 else f"{z:.2f}\\%")(100 * fs["full_sample_resid_var_reduction_E_AMKR"]),
    "residEqcom": (lambda z: "0.01\\% 미만" if abs(z) < 0.01 else f"{z:.2f}\\%")(100 * fs["full_sample_resid_var_reduction_E_QCOM"]),
    "nq": str(fs["n_quarters"]),
    "KSciabove": f(100 * fs["K_S_share_ci_above0"], 0), "KSciblow": f(100 * fs["K_S_share_ci_below0"], 0),
    "KEciabove": f(100 * fs["K_E_share_ci_above0"], 0), "KEciblow": f(100 * fs["K_E_share_ci_below0"], 0),
    "KIciabove": f(100 * fs["K_I_share_ci_above0"], 0), "KIciblow": f(100 * fs["K_I_share_ci_below0"], 0),
    "KSshufsig": f(100 * fs["K_S_share_shuffle_p_lt_05"], 0),
})
with open(REP / "numbers.tex", "w", encoding="utf8") as fh:
    fh.write("% 자동 생성: code/06_report_assets.py — 직접 고치지 말 것\n")
    for k, val in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")

# ---- 표: a_ij 연결 요약 ----
t = tab[tab["role"].isin(["S", "E"]) & (tab["value_main"] > 0)].copy()
t["year"] = pd.to_datetime(t["filing_date"]).dt.year
rows = []
for (s, c), g in t.groupby(["supplier", "customer_node"]):
    rule = "실명" if g["rule"].str.contains("공시 값").any() else ""
    if g["rule"].str.contains("R4").any():
        rule += ("·" if rule else "") + "하한 0.10"
    if g["rule"].str.contains("R5").any():
        rule += ("·" if rule else "") + "익명 배정"
    if g["rule"].str.contains("R3").any():
        rule += ("·" if rule else "") + "금액 계산"
    yrs = f"{g['year'].min()}--{g['year'].max()}" if g["year"].min() != g["year"].max() else f"{g['year'].min()}"
    rows.append((s, c, g["role"].iloc[0], yrs, g["value_main"].min(), g["value_main"].max(), len(g), rule))
lines = [r"\begin{table}[t]\centering\small",
         r"\caption{모델에 들어간 $a_{ij}>0$ 연결(메인 버전). 기간은 해당 값이 담긴 공시의 제출 연도, $n$은 공시 수. "
         r"근거: 실명=공시된 수치, 하한=수치 없는 실명 10\%+ 고객, 익명 배정=사용자 지정 규칙, 금액 계산=\tk{ICHR} 주석 금액. "
         r"전체 출처(URL·위치·인용)는 \texttt{data/aij\_table.csv}.}\label{tab:aij}",
         r"\begin{tabular}{@{}l l c c c c c l@{}}\toprule",
         r"공급사 $i$ & 고객 $j$ & 집합 & 공시 연도 & 최소 & 최대 & $n$ & 근거 \\ \midrule"]
for r in rows:
    lines.append(f"\\tk{{{r[0]}}} & \\tk{{{r[1]}}} & {r[2]} & {r[3]} & {r[4]:.2f} & {r[5]:.2f} & {r[6]} & {r[7]} \\\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
(REP / "aij_table.tex").write_text("\n".join(lines), encoding="utf8")

# ---- 표: 사건 목록 ----
pe = pd.read_csv(RES / "var60_per_event.csv").set_index("event")
lines = [r"\begin{tabular}{@{}c c c c r r c c c@{}}\toprule",
         r"사건 & 직전 저점 & 고점(사건일) & 붕괴 확인일 & 랠리 & 최대 낙폭 & $\Var_{60}$ 첫 경보 & 고점 $\Var_{60}$ & 붕괴 전 \\",
         r" & & & & 상승률 & & (고점 전 일수) & 백분위 & $\bar r_{[-20,-1]}$ \\ \midrule"]
for _, r in ev.iterrows():
    q = pe.loc[r["event"]]
    fa = q["var60_causal_main_first_alarm_days_before"]
    fa = "판정 불가" if pd.isna(q["var60_causal_main_pct_at_peak"]) else ("없음" if pd.isna(fa) else f"{int(fa)}일")
    pc = "--" if pd.isna(q["var60_causal_main_pct_at_peak"]) else f"{q['var60_causal_main_pct_at_peak']:.0f}"
    lines.append(f"{r['event']} & {r['trough_date']} & {r['peak_date']} & {r['crash_confirm_date']} & "
                 f"{100*r['rally_gain']:.0f}\\% & {100*r['max_drawdown_until_next_rally']:.0f}\\% & "
                 f"{fa} & {pc} & {m['per_event'][r['event']]['pre_window']:.2f} \\\\")
lines.append(r"\bottomrule\end{tabular}")
(REP / "events_table.tex").write_text("\n".join(lines), encoding="utf8")

# ---- 표: 사건 연구 요약 (지수 × 대역) ----
names = [("var60_causal_main", r"$\Var_{60}[r]$, 5--20일 (중심)"), ("r_causal_main", "$r$, 5--20일 (사전 메인)"),
         ("r_causal_aux", "$r$, 20--60일"), ("var60_causal_aux", r"$\Var_{60}[r]$, 20--60일"),
         ("r_zero_main", "$r$ 영위상, 5--20일$^\\dagger$"), ("r_zero_aux", "$r$ 영위상, 20--60일$^\\dagger$")]
lines = [r"\begin{tabular}{@{}l c c c c c c@{}}\toprule",
         r" & \multicolumn{2}{c}{붕괴 전 $[-20,-1]$} & \multicolumn{2}{c}{붕괴 후 $[0,20]$} & 랠리 $[-60,-41]$ & 경보 적중(전)\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"지수 & 사건/무작위 & $p$ & 사건/무작위 & $p$ & $p$ & 사건 / 무작위 \\ \midrule"]
for k, lab in names:
    s = st[k]
    d = 3 if "var" not in k else 4
    h = s["alarm_hits"]["lead"]
    lines.append(f"{lab} & {s['observed']['pre_window']:.{d}f}/{s['null_mean']['pre_window']:.{d}f} & {p(s['p_values']['pre_window'])} & "
                 f"{s['observed']['post_window']:.{d}f}/{s['null_mean']['post_window']:.{d}f} & {p(s['p_values']['post_window'])} & "
                 f"{p(s['p_values']['rally_window'])} & {h['n_hit']}/{h['n_evaluable']} vs {100*h['random_rate']:.0f}\\% \\\\")
for L in (125, 500):
    for k, lab in (("r_causal_main", "$r$"), ("var60_causal_main", r"$\Var_{60}[r]$")):
        h = lb[L]["studies"][k]["alarm_hits"]["lead"]
        lines.append(f"\\quad 경보 기준 {L}일: {lab} & & & & & & {h['n_hit']}/{h['n_evaluable']} vs {100*h['random_rate']:.0f}\\% \\\\")
lines.append(r"\bottomrule\end{tabular}")
(REP / "eventstudy_table.tex").write_text("\n".join(lines), encoding="utf8")

# ---- 표: 결합 강도 강건성 ----
labels = [("main", "메인 (창 250, 끊김=0)"), ("win63", "창 63일"), ("win125", "창 125일"), ("win500", "창 500일"),
          ("lapse_hold", "끊김 시 1년 유지"), ("anon_swap", "AEIS 익명 맞바꿈"), ("anon_intc", "LRCX 익명→INTC"),
          ("anon_none", "익명 배정 제거"), ("qcom20", "QCOM→AAPL 0.20"), ("qcom30", "QCOM→AAPL 0.30"),
          ("aux", "보조 대역 20--60일")]
lines = [r"\begin{tabular}{@{}l r r r c c r c c@{}}\toprule",
         r" & \multicolumn{5}{c}{전 기간 pooled (2017--2026)} & \multicolumn{3}{c}{분기별 롤링} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
         r"버전 & $K_I$ & $K_S$ & $K_E$ & $p_{\text{섞음}}(K_S)$ & $p_{\text{섞음}}(K_E)$ & 평균 $K_S$ & CI$>0$ & CI$<0$ \\ \midrule"]
for k, lab in labels:
    if k not in cs:
        continue
    s = cs[k]
    lines.append(f"{lab} & {s['full_sample']['K_I']:.3f} & {s['full_sample']['K_S']:.3f} & {s['full_sample']['K_E']:.3f} & "
                 f"{p(s['full_sample_shuffle']['K_S_p'])} & {p(s['full_sample_shuffle']['K_E_p'])} & "
                 f"{s['K_S_quarterly_mean']:.3f} & {100*s['K_S_share_ci_above0']:.0f}\\% & {100*s['K_S_share_ci_below0']:.0f}\\% \\\\")
lines.append(r"\bottomrule\end{tabular}")
(REP / "coupling_table.tex").write_text("\n".join(lines), encoding="utf8")
print("\n".join(f"{k} = {v}" for k, v in macros.items()))
