"""Claude: g(t) along the same mention-state path in both contexts (transfer16 specs)."""
import json, sys
B = sys.argv[1]; K = {"Gm025": -.25, "G0": 0, "G025": .25, "G05": .5, "G075": .75, "G1": 1, "G125": 1.25}
G = {}
for ctx in ["pignore", "pnote"]:
    d = json.load(open(f"{B}/transfer16_{ctx}.out.json", encoding="utf-8"))
    print(ctx, d["spec_sha"], d["engine"], [l.split("[")[1][:3] for l in d["table"].split("\n") if l.startswith("# ") and "[" in l])
    for w in ["light", "hard"]:
        a0, a1 = d["tasks"][f"{w}@{ctx}:a0"], d["tasks"][f"{w}@{ctx}:a1"]
        b = lambda t, r: (t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2
        for r, k in K.items():
            t = k if ctx == "pignore" else 1 - k
            G[(w, ctx, round(t, 2))] = b(a0, r) - b(a1, r)
T = sorted({k[2] for k in G})
for w in ["light", "hard"]:
    print(f"\n{w}   t: " + " ".join(f"{t:+6.2f}" for t in T))
    for ctx in ["pignore", "pnote"]:
        print(f"  {ctx:8s} " + " ".join(f"{G[(w,ctx,t)]:+6.2f}" for t in T))
    off = [G[(w, "pnote", t)] - G[(w, "pignore", t)] for t in T]; print("  offset   " + " ".join(f"{o:+6.2f}" for o in off))
    for ctx in ["pignore", "pnote"]:
        g = lambda t: G[(w, ctx, t)]
        sl = [(g(T[i+1]) - g(T[i])) / .25 for i in range(len(T)-1)]
        print(f"  slope {ctx:8s} " + " ".join(f"{s:+6.2f}" for s in sl))
        print(f"  T2 {ctx}: midpoint dev {abs(g(.5)-(g(0)+g(1))/2)/abs(g(1)-g(0)):.2f} of span {g(1)-g(0):+.2f}")
    s1 = [(G[(w,'pignore',T[i+1])]-G[(w,'pignore',T[i])]) for i in range(1,5)]; s2 = [(G[(w,'pnote',T[i+1])]-G[(w,'pnote',T[i])]) for i in range(1,5)]
    print("  T1 slope ratio pnote/pignore on [0,1]: " + " ".join(f"{b/a:.2f}" for a, b in zip(s1, s2)))
