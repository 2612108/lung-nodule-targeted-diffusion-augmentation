"""this study data gate: LIDC-IDRI reference nodules (>= 3 readers, mean diameter >= 3 mm; type from median texture as in the
earlier benchmark recipe) by type x size, scans with slice thickness <= 2.5 mm. Annotation database only, no images loaded."""
import sys, json, numpy as np, collections
np.int = int; np.float = float; np.bool = bool
import configparser; configparser.SafeConfigParser = configparser.ConfigParser
import pylidc as pl
scans = [s for s in pl.query(pl.Scan).all() if s.slice_thickness <= 2.5]
C = collections.Counter(); pats = set(); nsc = 0
def sz(d): return "<6" if d < 6 else "6-10" if d < 10 else "10-20" if d < 20 else ">=20"
for s in scans:
    nsc += 1; pats.add(s.patient_id)
    for cl in s.cluster_annotations():
        if len(cl) < 3: continue
        d = float(np.mean([a.diameter for a in cl]))
        if d < 3: continue
        t = int(np.median([a.texture for a in cl])); ty = "nonsolid" if t <= 2 else "part-solid" if t <= 4 else "solid"
        C[(ty, sz(d))] += 1
out = {"scans": nsc, "patients": len(pats), "counts": {f"{a}|{b}": v for (a, b), v in sorted(C.items())}, "total": sum(C.values())}
json.dump(out, open("/data/paper17/gate/lidc_type_size.json", "w"), indent=1); print(json.dumps(out, indent=1))
