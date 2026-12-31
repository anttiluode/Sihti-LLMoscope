"""Claude: strength sweep of the common direction (sweep_<fam>.spec), compared with Claude #1's common_<fam> runs."""
import json, sys, statistics as st
B = sys.argv[1]; F = ["light", "hard", "rich"]; C = ["pignore", "pnote", "pdrop", "noise"]
Ks = [(-2, "K_m2"), (-1, "K_m1"), (-.5, "K_mh"), (0, None), (.5, "K_ph"), (1, "K_p1"), (2, "K_p2")]
G = {c: {k: [] for k, _ in Ks} for c in C}; chk = []
for f in F:
    d = json.load(open(f"{B}/sweep_{f}.out.json", encoding="utf-8")); o = json.load(open(f"{B}/common_{f}.out.json", encoding="utf-8"))
    print(f, d["spec_sha"], [l.split("[")[1][:3] for l in d["table"].split("\n") if l.startswith("# ") and "[" in l])
    for c in C:
        t0, t1 = d["tasks"][f"{f}@{c}:a0"], d["tasks"][f"{f}@{c}:a1"]
        b = lambda t, r: (t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2
        g = lambda T0, T1, r: (b(T0, r) - b(T1, r)) if r else T0["bias_clean"] - T1["bias_clean"]
        for k, r in Ks: G[c][k].append(g(t0, t1, r))
        u0, u1 = o["tasks"][f"{f}@{c}:a0"], o["tasks"][f"{f}@{c}:a1"]
        chk += [abs(g(t0, t1, "K_p1") - g(u0, u1, "MeanP")) / 2, abs(g(t0, t1, "K_m1") - g(u0, u1, "MeanN")) / 2]
print(f"S0 max |K=±1 − Claude #1| effect diff {max(chk):.4f}")
M = {c: [st.median(G[c][k]) for k, _ in Ks] for c in C}; kk = [k for k, _ in Ks]
print("gap median    " + " ".join(f"{k:+6.1f}" for k in kk))
for c in C: print(f"{c:8s}      " + " ".join(f"{v:+6.2f}" for v in M[c]))
mono = {c: all(b >= a for a, b in zip(M[c], M[c][1:])) for c in C}; print("S1 monotone:", mono)
for c in C: print(f"  {c} per-target monotone {sum(all(G[c][kk[i+1]][j] >= G[c][kk[i]][j] for i in range(6)) for j in range(3))}/3")
ig = M["pignore"]; seg = [(ig[i], ig[i+1], kk[i+1]-kk[i]) for i in range(6)]
nz = (M["noise"][5] - M["noise"][4]) / .5; dr = (M["pdrop"][5] - M["pdrop"][4]) / .5
for lo, hi, dk in seg:
    if min(lo, hi) <= 4.5 <= max(lo, hi) or min(lo, hi) <= 5.3 <= max(lo, hi): print(f"S2 ignore slope through gap {lo:+.2f}->{hi:+.2f}: {(hi-lo)/dk:.2f}/K  vs noise {nz:.2f}  drop {dr:.2f}")
print(f"  ignore range {min(ig):+.2f}..{max(ig):+.2f}")
for c in ["pnote", "pdrop", "noise"]:
    r = [(G[c][-2][j] - G[c][0][j]) / (G[c][-1][j] - G[c][0][j]) for j in range(3)]
    print(f"S3 {c} Δ(−2)/Δ(−1) median {st.median(r):.2f} range {min(r):.2f}..{max(r):.2f}")
r = [(G["pignore"][2][j] - G["pignore"][0][j]) / (G["pignore"][1][j] - G["pignore"][0][j]) for j in range(3)]
print(f"S4 ignore Δ(+2)/Δ(+1) median {st.median(r):.2f} range {min(r):.2f}..{max(r):.2f}")
