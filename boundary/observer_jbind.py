"""Claude (ex-observer): binding / onset / targeted-fade analysis of jread_bind.out.json."""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
IG = [" ignore", " Ignore", " ignoring", " ignored", " disregard", " skip"]; NO = [" note", " Note", " notice", " noted"]
ANS = {"light": [" heavy", " dark"], "hard": [" soft", " easy"]}
fam = lambda c, F: sum(c[w]["lp"] for w in F) / len(F)
pos = ["the", "word", "mention", "period", "last"]; L = list(d["light@pnote:a0"]["mention"].keys())
C = {}
for w in ["light", "hard"]:
    for side in ["a0", "a1"]:
        n, i = d[f"{w}@pnote:{side}"], d[f"{w}@pignore:{side}"]
        for p in pos:
            for l in L:
                c = (fam(i[p][l], IG) - fam(i[p][l], NO)) - (fam(n[p][l], IG) - fam(n[p][l], NO))
                C.setdefault((w, p, l), []).append(c)
print("C (instruction contrast, nats), mean over a0/a1; light | hard")
print("layer   " + " ".join(f"{l:>11}" for l in L))
for p in pos:
    print(f"{p:8s}" + " ".join(f"{sum(C[('light',p,l)])/2:+5.1f}|{sum(C[('hard',p,l)])/2:+4.1f}" for l in L))
print("\nmentioned vs unmentioned answer at the mention, Ignore - Note (nats); task side picked by Note readout at l16")
for w in ["light", "hard"]:
    for side in ["a0", "a1"]:
        n, i = d[f"{w}@pnote:{side}"]["mention"], d[f"{w}@pignore:{side}"]["mention"]
        A = ANS[w]; m = max(A, key=lambda a: n["16"][a]["lp"]); u = [a for a in A if a != m][0]
        row = " ".join(f"{l}:{i[l][m]['lp']-n[l][m]['lp']:+.1f}/{i[l][u]['lp']-n[l][u]['lp']:+.1f}" for l in L if int(l) >= 18)
        rk = " ".join(f"{l}:{n[l][m]['rank']:.0f}->{i[l][m]['rank']:.0f}" for l in ["16", "20", "22", "24"])
        print(f"{w}:{side} mentioned{m!r} unmentioned{u!r}  {row}\n      rank mentioned Note->Ignore {rk}")
