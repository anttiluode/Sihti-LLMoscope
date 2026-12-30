# Analyse common_<family>.out.json: leave-one-family-out mean Note-Ignore direction on the mention @16.
import json, numpy as np
FAMS = ["light", "hard", "old", "hot", "rich"]
eff = {}  # (fam, style, k) -> {run: effect toward mentioned word}
for F in FAMS:
    D = json.load(open(f"common_{F}.out.json"))
    if "error" in D: raise SystemExit(f"{F}: {D['error']}")
    print(F, D["spec_sha"], sorted(set(g["status"] for g in D["tasks"].values())))
    for task, g in D["tasks"].items():
        st, k = task.split("@")[1].split(":"); sg = 1 if k == "a0" else -1
        R = g["runs"]; b0 = g["bias_clean"]
        eff[(F, st, k)] = {r: sg * ((v["m0"] + v["m1"]) / 2 - b0) for r, v in R.items()}
ws = [(F, k) for F in FAMS for k in ("a0", "a1")]
print("\nword        own@ign  MeanP/own(ign)  MeanN@note/own(ign)  Ctl/own(ign)  MeanP/own(drop)  MeanP/own(noise)")
c1, c2, c3d, c3n, c4 = [], [], [], [], []
for F, k in ws:
    oi = eff[(F, "pignore", k)]["Own"]
    a = eff[(F, "pignore", k)]["MeanP"] / oi; b = -eff[(F, "pnote", k)]["MeanN"] / oi
    c = eff[(F, "pignore", k)]["Ctl"] / oi
    d = eff[(F, "pdrop", k)]["MeanP"] / eff[(F, "pdrop", k)]["Own"]; n = eff[(F, "noise", k)]["MeanP"] / eff[(F, "noise", k)]["Own"]
    c1.append(a); c2.append(b); c4.append(abs(c)); c3d.append(d); c3n.append(n)
    print(f"{F+':'+k:10} {oi:+7.2f}  {a:+10.2f}  {b:+14.2f}  {c:+13.2f}  {d:+12.2f} ({eff[(F,'pdrop',k)]['Own']:+.2f})  {n:+10.2f} ({eff[(F,'noise',k)]['Own']:+.2f})")
med = lambda x: float(np.median(x))
print(f"\nC1 median {med(c1):+.2f}  C2 median {med(c2):+.2f}  C3 drop {med(c3d):+.2f} noise {med(c3n):+.2f}  C4 median|Ctl| {med(c4):.2f}")
