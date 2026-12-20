"""Apply the Protocol_v1 target rule: type x size cell (<6, 6-10, 10-20, >=20 mm) with the highest core-miss rate on LIDC test,
among cells with >= 15 LIDC training reference nodules (earlier benchmark nodules.csv). Ties merged. Writes results/target_stratum.json."""
import pandas as pd, json, numpy as np
B = "/data/paper17/earlier_benchmark"
def sz(d): return "<6" if d < 6 else "6-10" if d < 10 else "10-20" if d < 20 else ">=20"
N = pd.read_csv(f"{B}/meta/nodules.csv"); tr = N[(N.split == "train") & (N.ref == True)].copy(); tr["cell"] = tr.type + "|" + tr.diameter.map(sz)
T = pd.read_csv(f"{B}/results/lidc_test_per_nodule_miss.csv"); T["cell"] = T.type + "|" + T.diameter.map(sz)
ntr = tr.cell.value_counts(); g = T.groupby("cell").agg(n_test=("core_miss", "size"), core=("core_miss", "sum")); g["rate"] = g.core / g.n_test
g["n_train"] = ntr.reindex(g.index).fillna(0).astype(int); g["eligible"] = g.n_train >= 15
el = g[g.eligible]; best = el.rate.max(); tgt = sorted(el[el.rate == best].index)
out = dict(rule="highest core-miss rate among cells with >=15 LIDC train nodules; ties merged", target=tgt,
           table=g.reset_index().to_dict("records"), total_core=int(T.core_miss.sum()))
json.dump(out, open("/data/paper17/results/target_stratum.json", "w"), indent=1, default=str)
print(g.sort_values("rate", ascending=False).to_string()); print("TARGET", tgt)
