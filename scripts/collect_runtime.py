import glob
import json
import os
import pandas as pd

rows = []

for path in sorted(glob.glob("./results/eval/runtime_*.json")):
    with open(path, "r") as f:
        d = json.load(f)

    row = {"file": os.path.basename(path)}
    row.update(d)
    rows.append(row)

df = pd.DataFrame(rows)
out = "./results/eval/runtime_summary_table.csv"
df.to_csv(out, index=False)
print(df)
print(f"\nSaved: {out}")
