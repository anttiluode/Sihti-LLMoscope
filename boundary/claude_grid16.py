"""Claude: single-index (A) vs interaction (B) fit of the grid16 surface."""
import json, sys, numpy as np
from scipy.optimize import minimize_scalar, minimize
d = json.load(open(sys.argv[1], encoding="utf-8")); V = [0, .25, .5, .75, 1]
nm = lambda x: str(x).replace(".", "") if x not in (0, 1) else str(x)
for w in ["light", "hard"]:
    a0, a1 = d["tasks"][f"{w}@pignore:a0"], d["tasks"][f"{w}@pignore:a1"]
    b = lambda t, r: (t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2
    g0 = a0["bias_clean"] - a1["bias_clean"]
    S, F, G = [], [], []
    for s in V:
        for f in V:
            r = f"S{nm(s)}F{nm(f)}"; S.append(s); F.append(f); G.append(b(a0, r) - b(a1, r))
    S, F, G = map(np.array, (S, F, G))
    print(f"\n{w}: clean gap {g0:+.2f}; gap change grid (rows s = mention, cols f = question)")
    print("      f=" + " ".join(f"{f:>6}" for f in V))
    for i, s in enumerate(V): print(f"s={s:<4} " + " ".join(f"{G[i*5+j]-g0:+6.2f}" for j in range(5)))
    def rms(idx):
        X = np.column_stack([idx**p for p in range(4)]); c, *_ = np.linalg.lstsq(X, G, rcond=None)
        return np.sqrt(np.mean((G - X @ c) ** 2))
    rA = minimize_scalar(lambda bt: rms(S + bt * F), bounds=(0.05, 5), method="bounded")
    rB = min((minimize(lambda p: rms(S + p[0] * F + p[1] * S * F), x0=[rA.x, g0], method="Nelder-Mead") for g0 in (-1, 0, 1)), key=lambda r: r.fun)
    # model-free: linear additive surface and full bilinear
    XL = np.column_stack([np.ones_like(S), S, F]); XI = np.column_stack([XL, S * F])
    rl = np.sqrt(np.mean((G - XL @ np.linalg.lstsq(XL, G, rcond=None)[0]) ** 2)); ri = np.sqrt(np.mean((G - XI @ np.linalg.lstsq(XI, G, rcond=None)[0]) ** 2))
    print(f"A: beta {rA.x:.3f} RMS {rA.fun:.3f}   B: beta {rB.x[0]:.3f} gamma {rB.x[1]:+.3f} RMS {rB.fun:.3f}  (B/A {rB.fun/rA.fun:.2f})")
    print(f"ref: plain linear s+f RMS {rl:.3f}; linear + s*f RMS {ri:.3f}")
    # mention slope at f=0 vs f=1
    sl = lambda j: np.polyfit(V, [G[i*5+j] for i in range(5)], 1)[0]
    print("mention slope (per unit s) by f: " + " ".join(f"f{f}:{sl(j):.2f}" for j, f in enumerate(V)))
