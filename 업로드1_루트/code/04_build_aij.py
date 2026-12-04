"""4단계: 수집·검증된 공시 원자료(data/edgar/aij_<T>_verified.csv) → 모델용 a_ij 표.

출력
- data/aij_table.csv      : (공급사 i, 고객 노드 j, 적용 시작일=제출일) 마다 버전별 a_ij 값 + 출처(URL·위치·인용)
- data/aij_review.csv     : 저자 대조용 — 원자료 모든 행 + 모델 반영 여부와 사유
- results/aij_rules.md    : 적용 규칙 요약

규칙 (결합 추정 전에 확정, config changelog 에 기록)
 R1 갱신 공시: 10-K는 항상 그 공급사의 고객 벡터를 새로 정한다. 10-Q는 고객을 '실명'으로 하나 이상
    밝힌 경우에만 갱신으로 본다(익명만 있거나 공시가 없는 10-Q는 갱신 아님).
 R2 행 선택: 각 공시에서 그 공시 자체 기간의 값만 쓴다 (10-K: 가장 최근 FY, 10-Q: 가장 최근 분기 Q, 없으면 YTD).
 R3 합계(combined)·부문(segment) 비율은 쓰지 않는다. 단 ICHR(FY2022~)은 주석 표의 고객별 매출 금액 ÷ 총매출로
    개별 비율을 계산해 쓴다(검증 메모의 금액).
 R4 실명이지만 숫자가 없는 '10% 이상' 고객: 하한 0.10 (QCOM→AAPL 규칙을 일반화).
    QCOM은 'Apple과 그 위탁생산업체(suppliers to Apple)'를 AAPL 연결로 본다.
 R5 익명 배정(사용자 지정): AEIS 익명 중 큰 순서대로 → AMAT, LRCX. LRCX는 고객 실명이 없는 10-K에서
    가장 작은 익명 비율 → MU. 그 밖의 익명 고객은 제외.
 R6 노드: 티커가 S면 'S', 나스닥 상장이고 S 밖이면 'E'(외생), 그 밖(NYSE·해외·비상장·익명)은 'X'(제외).
 R7 갱신 공시에서 언급되지 않거나 10% 미만(lt10)인 고객 = 0 (끊김 처리; 1년 유지 버전은 05에서).
"""
import re

import numpy as np
import pandas as pd

from common import RES, ROOT, load_cfg

cfg = load_cfg()
S = cfg["data"]["S"]
NASDAQ_E = {"AAPL", "NVDA", "ASML"}       # 원자료에서 확인된, S 밖 나스닥 상장 고객
EDGAR = ROOT / "data" / "edgar"

raw = []
for t in S:
    v = EDGAR / f"aij_{t}_verified.csv"
    f = v if v.exists() else EDGAR / f"aij_{t}.csv"
    d = pd.read_csv(f, dtype=str)
    d["source_file"] = f.name
    raw.append(d)
raw = pd.concat(raw, ignore_index=True)
for c in ("verify_status", "verify_note"):
    if c not in raw:
        raw[c] = ""
raw["pct"] = pd.to_numeric(raw["pct"], errors="coerce")
raw["filing_date"] = pd.to_datetime(raw["filing_date"])
raw["period_end"] = pd.to_datetime(raw["period_end"], errors="coerce")
raw["rid"] = np.arange(len(raw))
raw["used"] = "no"
raw["reason"] = ""


def node_of(r):
    tk = str(r["customer_ticker"]) if pd.notna(r["customer_ticker"]) else ""
    name = str(r["customer_raw"])
    if r["supplier"] == "QCOM" and re.search(r"apple", name, re.I):
        return "AAPL"                                   # R4: Apple 및 위탁생산업체
    for s in S:
        if re.fullmatch(rf"{s}", tk.strip()):
            return s
    for e in NASDAQ_E:
        if re.fullmatch(rf"{e}", tk.strip()):
            return e
    return None


def role_of(node):
    if node in S:
        return "S"
    if node in NASDAQ_E:
        return "E"
    return "X"


rows = []
for sup, g in raw.groupby("supplier"):
    for (form, fd), f in g.groupby(["form", "filing_date"]):
        is_k = form.startswith("10-K")
        named = f[(f["named"] == "Y") & ~f["customer_raw"].str.startswith("(")]
        if not is_k and named.empty and not (sup == "AEIS" and (f["named"] == "N").any() and False):
            raw.loc[f.index, "reason"] = "R1: 실명 고객 없는 10-Q → 갱신 아님"
            continue
        # R2: 이 공시 자체 기간
        if is_k:
            cur = f[f["period_type"] == "FY"]
            if cur.empty:
                cur = f
        else:
            cur = f[f["period_type"] == "Q"]
            if cur.empty:
                cur = f[f["period_type"] == "YTD"]
        pe = cur["period_end"].max()
        cur = cur[cur["period_end"] == pe] if pd.notna(pe) else cur
        raw.loc[f.index.difference(cur.index), "reason"] = "R2: 이전 기간 비교치(이 공시 기간 아님)"
        vec = {}          # node -> dict(values, row)
        anon = []
        for i, r in cur.iterrows():
            basis = str(r["basis"]).lower()
            if "segment" in basis:
                raw.loc[i, "reason"] = "R3: 부문 비율"
                continue
            if r["pct_type"] == "combined":
                if sup == "ICHR":
                    m = re.search(r"dollars\s+([\d,]+)\s*/\s*([\d,]+)\s*=\s*([0-9.]+)", str(r["verify_note"]))
                    nd = node_of(r)
                    if m and nd:
                        val = float(m.group(1).replace(",", "")) / float(m.group(2).replace(",", ""))
                        vec[nd] = dict(v=val, row=i, rule=f"R3: ICHR 주석 금액 {m.group(1)}/{m.group(2)}")
                        continue
                raw.loc[i, "reason"] = "R3: 합계 비율(개별 아님)"
                continue
            nd = node_of(r)
            if r["named"] == "N" or nd is None and r["named"] != "Y":
                anon.append(i)
                continue
            if nd is None:
                raw.loc[i, "reason"] = "R6: 나스닥 밖 고객(제외)"
                continue
            if r["pct_type"] == "lt10":
                vec.setdefault(nd, dict(v=0.0, row=i, rule="R7: 10% 미만 명시"))
                continue
            if pd.isna(r["pct"]):
                vec[nd] = dict(v=0.10, row=i, rule="R4: 숫자 없는 10% 이상 → 하한 0.10")
            else:
                vec[nd] = dict(v=float(r["pct"]), row=i, rule="공시 값")
        # R5 익명 배정
        an = cur.loc[anon]
        an = an[an["pct"].notna() & (an["pct_type"] != "combined")].sort_values("pct", ascending=False)
        assign = {}
        if sup == "AEIS" and len(an) >= 2:
            assign = {"main": [("AMAT", an.index[0]), ("LRCX", an.index[1])],
                      "swap": [("AMAT", an.index[1]), ("LRCX", an.index[0])]}
        if sup == "LRCX" and is_k and len(an) >= 1 and named.empty:
            assign = {"main": [("MU", an.index[-1])], "intc": [("INTC", an.index[-1])]}
        for i in anon:
            raw.loc[i, "reason"] = "익명(배정 규칙 없음) → 제외"
        # 노드 집합: 이 공급사의 모든 공시에서 한 번이라도 S/E 로 나온 노드는 0 행도 남긴다
        out = {}
        for nd, dd in vec.items():
            out[nd] = dict(value_main=dd["v"], rule=dd["rule"], row=dd["row"])
        for ver, lst in assign.items():
            for nd, i in lst:
                raw.loc[i, "reason"] = f"R5: 익명 배정 ({sup}: {ver} → {nd})"
                o = out.setdefault(nd, dict(value_main=0.0, rule="", row=i))
                o[f"value_anon_{ver}"] = float(cur.loc[i, "pct"])
                o["rule"] = (o["rule"] + "; " if o["rule"] else "") + f"R5 익명 배정({ver})"
                if ver == "main":
                    o["value_main"] = float(cur.loc[i, "pct"])
                    o["row"] = i
        for nd, o in out.items():
            rows.append(dict(supplier=sup, customer_node=nd, role=role_of(nd), form=form,
                             filing_date=fd.date(), period_end=pe.date() if pd.notna(pe) else None, **o))
        # 모델에 반영된 행 표시
        for nd, o in out.items():
            if role_of(nd) in ("S", "E"):
                prev = raw.loc[o["row"], "reason"] if raw.loc[o["row"], "used"] == "yes" else ""
                lab = f"{nd}: {o['rule']}"
                raw.loc[o["row"], ["used", "reason"]] = ["yes", f"{prev} | {lab}" if prev else lab]
            else:
                raw.loc[o["row"], "reason"] = "R6: 나스닥 밖 고객(제외)"
        if not out:
            rows.append(dict(supplier=sup, customer_node="(none)", role="X", form=form,
                             filing_date=fd.date(), period_end=pe.date() if pd.notna(pe) else None,
                             value_main=0.0, rule="갱신 공시: S/E 고객 없음", row=cur.index[0] if len(cur) else f.index[0]))

tab = pd.DataFrame(rows)
# 버전 열 채우기 (익명 배정이 들어간 행만 버전마다 달라진다)
for c in ("value_anon_main", "value_anon_swap", "value_anon_intc"):
    if c not in tab:
        tab[c] = np.nan
anon_any = tab[["value_anon_main", "value_anon_swap", "value_anon_intc"]].notna().any(axis=1)
lrcx_main = tab["value_anon_main"].notna() & (tab["supplier"] == "LRCX")
tab["value_anon_swap"] = np.where(tab["value_anon_swap"].notna(), tab["value_anon_swap"], tab["value_main"])
tab["value_anon_intc"] = np.where(tab["value_anon_intc"].notna(), tab["value_anon_intc"],
                                  np.where(lrcx_main, 0.0, tab["value_main"]))
tab["value_anon_none"] = np.where(anon_any, 0.0, tab["value_main"])
tab = tab.drop(columns="value_anon_main")
qa = (tab["supplier"] == "QCOM") & (tab["customer_node"] == "AAPL") & tab["rule"].str.contains("R4")
for k, v in (("value_qcom20", 0.20), ("value_qcom30", 0.30)):
    tab[k] = tab["value_main"]
    tab.loc[qa, k] = v
# 출처 정보
src = raw.set_index("rid")
tab["url"] = [raw.loc[r, "url"] for r in tab["row"]]
tab["accession"] = [raw.loc[r, "accession"] for r in tab["row"]]
tab["customer_raw"] = [raw.loc[r, "customer_raw"] for r in tab["row"]]
tab["location"] = [raw.loc[r, "location"] for r in tab["row"]]
tab["quote"] = [raw.loc[r, "quote"] for r in tab["row"]]
tab["verify_status"] = [raw.loc[r, "verify_status"] for r in tab["row"]]
tab = tab.drop(columns="row").sort_values(["supplier", "filing_date", "customer_node"])
cols = ["supplier", "customer_node", "role", "form", "filing_date", "period_end", "value_main",
        "value_anon_swap", "value_anon_intc", "value_anon_none", "value_qcom20", "value_qcom30",
        "rule", "customer_raw", "url", "accession", "location", "quote", "verify_status"]
tab = tab[cols]
tab.to_csv(ROOT / "data" / "aij_table.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

rev = raw.drop(columns=["rid"]).copy()
rev["filing_date"] = rev["filing_date"].dt.date
rev["period_end"] = rev["period_end"].dt.date
rev.loc[(rev["used"] == "no") & (rev["reason"] == ""), "reason"] = "갱신 공시 내 S/E 아닌 고객 또는 중복"
rev.to_csv(ROOT / "data" / "aij_review.csv", index=False, encoding="utf-8-sig")

(RES / "aij_rules.md").write_text("# a_ij 처리 규칙 (04_build_aij.py)\n\n" + __doc__, encoding="utf-8")
m = tab[tab["role"].isin(["S", "E"])]
print(m.pivot_table(index=["supplier", "customer_node"], columns=pd.to_datetime(m["filing_date"]).dt.year,
                    values="value_main", aggfunc="last").round(3).to_string())
print("E nodes:", sorted(m.loc[m.role == "E", "customer_node"].unique()))
print("rows:", len(tab), " used raw rows:", int((rev["used"] == "yes").sum()), "/", len(rev))
