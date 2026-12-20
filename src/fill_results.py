"""Fill manuscript/results_template.md with numbers from results/*.json (no hand-typed numbers).
Writes manuscript/results_filled.md. Keys whose source is not yet available (arm E, 3D RetinaNet) stay as {key}
and are listed at the end of the run. Run again after every new analysis.json."""
import json, re, glob, csv
H = "/data/paper17"
A = json.load(open(f"{H}/results/analysis.json"))
G = json.load(open(f"{H}/results/realism_gate.json"))
Dt = A["detectors"]
V = {}
pp = lambda x: f"{x * 100:+.1f}"
ci = lambda c: f"{c[0] * 100:+.1f} to {c[1] * 100:+.1f}"
pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
s3 = lambda x: f"{x:.3f}"


def get(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


# 3.1 synthetic nodules
sites = list(csv.DictReader(open(f"{H}/data/arms/sites.csv")))
V["n_host_scans"] = f"{len({r['scan'] for r in sites}):,}"
m = re.search(r"There are \d+ such nodules and (\d+) slices", open(f"{H}/Protocol_v1.md").read())
if m: V["n_poolE"] = m.group(1)
V["auc_D"] = f"{G['D_vs_real_lt6']['auc_real_vs_syn']:.2f}"
V["auc_C"] = f"{G['C_vs_real_all']['auc_real_vs_syn']:.2f}"
V["fd_C"] = f"{G['C_vs_real_all']['frechet_pca32']:.0f}"
V["fd_ref_C"] = f"{G['C_vs_real_all']['frechet_real_halves']:.0f}"
# 3.2 reproduction (seed 0, YOLO11n, arm A)
e = json.load(open(f"{H}/results/eval_A_11n_s0.json"))
V["cpmA11_lidc"] = s3(e["lidc_test"]["cpm"]); V["cpmA11_nlst"] = s3(e["nlst501"]["cpm"])
# 3.3-3.5 per detector
for det in ("11n", "26n", "r3d"):
    R = Dt.get(det, {})
    for arm in ("A", "D"):
        x = get(R, "sens_lt6", "nlst501", arm)
        if x is not None: V[f"s{arm}_{det}"] = s3(x)
    for a in ("A", "B", "C", "E"):
        c = get(R, "primary", f"D-{a}")
        if c is None: continue
        V[f"dD{a}_{det}"] = pp(c["diff"])
        if a == "A":
            V[f"ciDA_{det}"] = ci(c["ci"]); V[f"pDA_{det}"] = pv(c.get("p_holm", c["p"]))
            V["n_lt6"] = f"{c['n']:,}"; V["n_pat_lt6"] = f"{c['n_participants']:,}"
    c = get(R, "lidc_test_lt6", "D-A")
    if c: V[f"dDA_lidc_{det}"] = f"{pp(c['diff'])} ({ci(c['ci'])})"
    c = get(R, "harm", "nlst501_ge6")
    if c: V[f"dGE6_{det}"] = pp(c["diff"]); V[f"lbGE6_{det}"] = pp(c["ci"][0])
    c = get(R, "harm", "nlst501_solid")
    if c: V[f"dSOL_{det}"] = f"{pp(c['diff'])} ({ci(c['ci'])})"
J = A.get("shared_miss_jaccard_nlst_lt6", {})
for a in ("A", "D"):
    if a in J: V[f"jac{a}"] = f"{J[a]:.2f}"

T = open(f"{H}/manuscript/results_template.md").read()
body = T.split("\n", 1)[1] if T.startswith("# 3. Results (template") else T
out = re.sub(r"\{([A-Za-z0-9_]+)\}", lambda mm: V.get(mm.group(1), mm.group(0)), body)
open(f"{H}/manuscript/results_filled.md", "w").write("# 3. Results (filled by src/fill_results.py)\n" + out)
left = sorted(set(re.findall(r"\{([A-Za-z0-9_]+)\}", out)) - {"key"})
print("filled", len(V), "keys; still open:", left)
