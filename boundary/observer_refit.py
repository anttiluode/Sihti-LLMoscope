"""Observer reanalysis of state_ign/state_note: c = -M/D, D = X - M, predictors s0 (clean bias toward mention), d."""
import json, sys, numpy as np
B = sys.argv[1]
pts = []
for f, st in [("state_ign.out.json", "pignore"), ("state_note.out.json", "pnote")]:
    d = json.load(open(f"{B}/{f}", encoding="utf-8"))
    for task, t in d["tasks"].items():
        sgn = 1 if task.endswith(":a0") else -1            # toward the mentioned answer
        s0 = sgn * t["bias_clean"]
        for r in t["runs"]:
            if not r.startswith("P"): continue
            P, M = t["runs"][r], t["runs"]["M" + r[1:]]
            X = sgn * ((P["m0"] + P["m1"]) / 2 - t["bias_clean"])
            Mr = sgn * ((M["m0"] + M["m1"]) / 2 - t["bias_clean"])
            D = X - Mr
            pts.append(dict(task=task, ctx=st, k=r, s0=s0, X=X, M=Mr, D=D, d=D, c=-Mr / D, e=P["ent"], r=Mr / X if abs(X) > 1e-9 else np.nan))
c = np.array([p["c"] for p in pts]); n = len(c)
print(f"n={n}  0<c<1: {np.mean((c>0)&(c<1)):.0%}  c range {c.min():.2f}..{c.max():.2f}  median {np.median(c):.2f}")
print(f"|D| range {min(abs(p['D']) for p in pts):.2f}..{max(abs(p['D']) for p in pts):.2f}")
def fit(cols, y="c"):
    Y = np.array([p[y] for p in pts]); Xm = np.column_stack([np.ones(n)] + [np.array([p[k] if k!='ctx' else float(p['ctx']=='pnote') for p in pts]) for k in cols])
    b, *_ = np.linalg.lstsq(Xm, Y, rcond=None); res = Y - Xm @ b
    return 1 - res.var() / Y.var(), b
for cols in [["s0"], ["d"], ["s0","d"], ["s0","d","e"], ["s0","d","ctx"], ["s0","d","e","ctx"], ["e"]]:
    R2, b = fit(cols); print(f"c ~ {' + '.join(cols):16s} R2 {R2:.2f}  coef " + " ".join(f"{k} {v:+.3f}" for k, v in zip(["1"]+cols, b)))
for p in sorted(pts, key=lambda p: (p["ctx"], p["task"], p["d"])): print(f"{p['ctx']:7s} {p['task']:17s} {p['k']:6s} s0 {p['s0']:+6.2f} D {p['D']:+6.2f} M {p['M']:+6.2f} c {p['c']:+.2f} e {p['e']:.2f}")
