"""Claude: cross-family transfer matrix at the mention, resid[16] (xfam16.spec)."""
import json, sys, statistics as st
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d["spec_sha"], d["engine"], [l.split("[")[1][:3] for l in d["table"].split("\n") if l.startswith("# ") and "[" in l])
W = {"light": ["heavy", "dark"], "hard": ["soft", "easy"], "old": ["young", "new"], "hot": ["cold", "mild"], "rich": ["poor", "bland"]}
tg = [(f, k) for f in W for k in ("a0", "a1")]; nm = lambda f, k: W[f][0 if k == "a0" else 1]
S = {}
for f, k in tg:
    t = d["tasks"][f"{f}@pignore:{k}"]; sg = 1 if k == "a0" else -1; b0 = t["bias_clean"]
    v = lambda r: sg * ((t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2 - b0)
    own = v("Own"); S[(f, k)] = {"own": own, "ownB": v("OwnB") / own} | {(g, j): v(f"D_{g}_{j}") / own for g, j in tg}
print("donor→   " + " ".join(f"{nm(g,j):>6}" for g, j in tg) + "   own(logit)")
for f, k in tg:
    print(f"{nm(f,k):7s}  " + " ".join(f"{S[(f,k)][(g,j)]:+6.2f}" for g, j in tg) + f"   {S[(f,k)]['own']:+.2f}")
diag = [S[t][t] for t in tg]; within = [S[(f,k)][(f,j)] for f, k in tg for j in ("a0","a1") if j != k]
across = [S[(f,k)][(g,j)] for f, k in tg for g, j in tg if g != f]
print(f"M0 diag {min(diag):.4f}..{max(diag):.4f}  OwnB {min(S[t]['ownB'] for t in tg):.4f}..{max(S[t]['ownB'] for t in tg):.4f}")
print(f"within-family median {st.median(within):.2f} (n {len(within)})  across median {st.median(across):.2f} (n {len(across)})  across >0: {sum(x>0 for x in across)}/{len(across)}")
print("across, by target (median): " + " ".join(f"{nm(f,k)} {st.median([S[(f,k)][(g,j)] for g,j in tg if g!=f]):+.2f}" for f, k in tg))
print("across, by donor (median):  " + " ".join(f"{nm(g,j)} {st.median([S[(f,k)][(g,j)] for f,k in tg if f!=g]):+.2f}" for g, j in tg))
