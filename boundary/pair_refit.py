"""Per-pair refit of state_ign/state_note (?pairs&nolog outputs): does clean entropy e0 predict c within one context?"""
import json, sys, numpy as np
B = sys.argv[1] if len(sys.argv) > 1 else "."
pts = []
for f, ctx in [("state_ign_pairs.json", 0.0), ("state_note_pairs.json", 1.0)]:
    d = json.load(open(f"{B}/{f}", encoding="utf-8"))
    for task, t in d["tasks"].items():
        sgn = 1 if task.endswith(":a0") else -1
        for i, row in enumerate(t["pairs"]):
            b0 = (row["clean"]["m0"] + row["clean"]["m1"]) / 2
            for r in row:
                if not r.startswith("P"): continue
                X = sgn * ((row[r]["m0"] + row[r]["m1"]) / 2 - b0)
                M = sgn * ((row["M" + r[1:]]["m0"] + row["M" + r[1:]]["m1"]) / 2 - b0)
                D = X - M
                if abs(D) < .3: continue
                pts.append(dict(ctx=ctx, task=task, c=-M / D, s0=sgn * b0, d=D, e0=row["clean"]["ent"]))
c = np.array([p["c"] for p in pts])
print(f"n={len(pts)}  c median {np.median(c):.2f}  0<c<1 {np.mean((c > 0) & (c < 1)):.0%}")
def fit(P, cols, dummies=False):
    y = np.array([p["c"] for p in P]); X = [np.ones(len(P))] + [np.array([p[k] for p in P]) for k in cols]
    if dummies:
        ts = sorted({p["task"] for p in P})[1:]; X += [np.array([float(p["task"] == t) for p in P]) for t in ts]
    X = np.column_stack(X); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b
for name, P in [("Ignore", [p for p in pts if p["ctx"] == 0]), ("Note", [p for p in pts if p["ctx"] == 1]), ("pooled", pts)]:
    e = np.array([p["e0"] for p in P])
    print(f"{name}: n {len(P)}  e0 {e.min():.2f}..{e.max():.2f} sd {e.std():.2f}")
    for cols, dm in [(["s0", "d"], False), (["s0", "d", "e0"], False), (["s0", "d"], True), (["s0", "d", "e0"], True)] + \
                    ([(["s0", "d", "e0", "ctx"], False), (["s0", "d", "ctx"], False)] if name == "pooled" else []):
        R2, b = fit(P, cols, dm)
        print(f"   c ~ {' + '.join(cols):18s}{' + task' if dm else '':7s} R2 {R2:.3f}  " + " ".join(f"{k} {v:+.3f}" for k, v in zip(cols, b[1:])))
