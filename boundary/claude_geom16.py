"""Claude: matched-geometry transfer at resid[16] (geom16 specs)."""
import json, sys
B = sys.argv[1]; V = {}
names = {("light","a0"):"heavy",("light","a1"):"dark",("hard","a0"):"soft",("hard","a1"):"easy"}
for tg in ["a0", "a1"]:
    d = json.load(open(f"{B}/geom16_{tg}.out.json", encoding="utf-8")); sg = 1 if tg == "a0" else -1
    for w in ["light", "hard"]:
        t = d["tasks"][f"{w}@pignore:{tg}"]; b0 = t["bias_clean"]
        V[names[(w, tg)]] = {r: sg * ((x["m0"] + x["m1"]) / 2 - b0) for r, x in t["runs"].items()}
m = lambda f: sum(f(V[n]) for n in V) / 4
print("P      Own     X     share | Xf13 share  cost | Of13/Own")
for P in ["last", "ment", "pre", "all"]:
    sh = m(lambda v: v[f"X_{P}"] / v[f"Own_{P}"]); s13 = m(lambda v: v[f"Xf13_{P}"] / v[f"Own_{P}"])
    print(f"{P:5s} {m(lambda v: v[f'Own_{P}']):+6.2f} {m(lambda v: v[f'X_{P}']):+6.2f}  {sh:+.2f} | {s13:+.2f}  {sh-s13:+.2f} | {m(lambda v: v[f'Of13_{P}']/v[f'Own_{P}']):.2f}")
    print("      per word share: " + " ".join(f"{n} {V[n][f'X_{P}']/V[n][f'Own_{P}']:+.2f}" for n in V))
base = m(lambda v: v["X_all"] / v["Own_all"])
for r in ["XQ13", "XKV13", "XfA"]: print(f"{r}: share {m(lambda v: v[r]/v['Own_all']):+.2f} cost {base - m(lambda v: v[r]/v['Own_all']):+.2f}")
costs = {h: base - m(lambda v: v[f"F{h}"] / v["Own_all"]) for h in range(16)}
print("head scan cost (P=all): " + " ".join(f"H{h} {c:+.3f}" for h, c in sorted(costs.items(), key=lambda kv: -kv[1])))
