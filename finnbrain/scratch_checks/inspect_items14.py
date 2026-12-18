import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/arghasre/olson/finnbrain")
from finnbrain_xgb import load, WAVE_ANSWERED_MIN
import openpyxl
wb = openpyxl.load_workbook("/scratch/arghasre/olson/data/FinnBrain_data/Data_REQ1350_260526_GW14.xlsx", read_only=True)
print("sheets:", wb.sheetnames)
other, waves = load("/scratch/arghasre/olson/data/FinnBrain_data")
W = waves["GW14"]; W = W[W.notna().mean(1) >= WAVE_ANSWERED_MIN]
inst = lambda c: re.match(r"[A-Za-z]+", c).group(0)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for name, cols in pd.Series(W.columns).groupby(pd.Series(W.columns).map(inst)):
    cols = list(cols); D = W[cols]
    print(f"\n===== {name} ({len(cols)} items)")
    vals = {c: sorted(D[c].dropna().unique().tolist()) for c in cols}
    tot = D.sum(1, min_count=1)
    rows = []
    for c in cols:
        rest = tot - D[c].fillna(0)
        rows.append({"item": c, "values": str(vals[c])[:60], "miss%": round(100*D[c].isna().mean(),1),
                     "mean": round(D[c].mean(),2), "r_item_rest": round(D[c].corr(rest, method="spearman"),3)})
    print(pd.DataFrame(rows).to_string(index=False))
    if name in ("TADS", "hassle", "BNSQ", "PRAQ", "AIS"):
        C = D.corr(method="spearman").round(2)
        print(C.to_string())
