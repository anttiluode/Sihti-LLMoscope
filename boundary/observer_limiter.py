"""Observer: limiter test. Gap per task (signed toward mention), direct push D measured with late MLPs frozen."""
import json, sys
B = sys.argv[1]; pts = []
for f in ["limiter_ign.out.json", "limiter_note.out.json"]:
    d = json.load(open(f"{B}/{f}", encoding="utf-8"))
    print(f, d["spec_sha"], d["engine"], [l.split('[')[1][:3] for l in d["table"].split("\n") if l.startswith("# ") and "[" in l])
    for task, t in d["tasks"].items():
        s = 1 if task.endswith(":a0") else -1; R = t["runs"]
        g = lambda r: s * ((R[r]["m0"] + R[r]["m1"]) / 2 - t["bias_clean"])
        e0 = R["Zero"]["ent"]
        for r in R:
            if r[0] != "P": continue
            k = r[1:]; X, M, D = g(r), g("M" + k), g("D" + k)
            pts.append(dict(f=f[8:12], task=task, k=k, X=X, M=M, D=D, add=X - M, c=-M / D,
                            deD=R["D" + k]["ent"] - e0, deM=R["M" + k]["ent"] - e0, deP=R[r]["ent"] - e0, e0=e0))
n = len(pts); ok1 = sum(abs(p["D"] - p["add"]) <= .1 * abs(p["D"]) for p in pts)
print(f"E1: {ok1}/{n} within 10%   max rel err {max(abs(p['D']-p['add'])/abs(p['D']) for p in pts):.3f}")
big = [p for p in pts if abs(p["deD"]) > .05]; opp = sum(p["deM"] * p["deD"] < 0 for p in big)
print(f"E2: {opp}/{len(big)} opposite sign  ({len(big)} of {n} have |deD|>.05)")
sh = [-p["deM"] / p["deD"] for p in big]; cc = [p["c"] for p in big]
print(f"E3: mean entropy share {sum(sh)/len(sh):+.2f}  mean c {sum(cc)/len(cc):.2f}  diff {sum(sh)/len(sh)-sum(cc)/len(cc):+.2f}")
for p in pts: print(f"{p['f']} {p['task']:17s} k{p['k']:3s} D {p['D']:+6.2f} X-M {p['add']:+6.2f} c {p['c']:.2f} | e0 {p['e0']:.2f} deD {p['deD']:+.3f} deM {p['deM']:+.3f} deP {p['deP']:+.3f}" + (f" share {-p['deM']/p['deD']:+.2f}" if abs(p['deD'])>.05 else ""))
# exploratory (post hoc): net-based entropy share ce = 1 - deP/deD, the exact analogue of c = 1 - X/D
ce = [1 - p["deP"] / p["deD"] for p in pts]
print(f"post hoc ce: mean {sum(ce)/n:.2f}  range {min(ce):.2f}..{max(ce):.2f}  mean c {sum(p['c'] for p in pts)/n:.2f}  in (0,1): {sum(0<x<1 for x in ce)}/{n}")
for grp, sel in [("sharpening push (deD<0)", lambda p: p["deD"] < 0), ("flattening push (deD>0)", lambda p: p["deD"] > 0)]:
    v = [1 - p["deP"] / p["deD"] for p in pts if sel(p)]; w = [p["c"] for p in pts if sel(p)]
    print(f"  {grp}: n {len(v)}  ce mean {sum(v)/len(v):.2f}  c mean {sum(w)/len(w):.2f}")
