"""검토한 SEC 공시 목록 저장 (보고서의 '10-K·10-Q 439건' 근거).

edgar_tools.list_filings 로 S 10개사의 10-K·10-Q(정정공시 포함, 2016-01-01~2026-11-17)를 나열해
results/filings_reviewed.csv 로 저장하고, 고객 기재가 있는 공시(data/aij_review.csv)와 대조한다.
"""
import pandas as pd

import edgar_tools as e
from common import RES, ROOT

rows = []
for t in e.CIK:
    for f in e.list_filings(t):
        rows.append(dict(supplier=t, **f))
df = pd.DataFrame(rows).sort_values(["supplier", "filing_date"])
df.to_csv(RES / "filings_reviewed.csv", index=False)
rev = pd.read_csv(ROOT / "data" / "aij_review.csv")
with_rows = rev.groupby(["supplier", "form", "filing_date"]).ngroups
print("filings listed:", len(df), "by form:", df["form"].value_counts().to_dict())
print("filings with customer rows in aij_review.csv:", with_rows)
