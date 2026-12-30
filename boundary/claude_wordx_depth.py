"""Claude: cross-word transfer share by depth (wordx_depth specs)."""
import json, sys
B = sys.argv[1]; S = {}
for tg in ["a0", "a1"]:
    d = json.load(open(f"{B}/wordx_depth_{tg}.out.json", encoding="utf-8")); sg = 1 if tg == "a0" else -1
    for w in ["light", "hard"]:
        t = d["tasks"][f"{w}@pignore:{tg}"]; b0 = t["bias_clean"]
        v = lambda r: sg * ((t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2 - b0)
        for p in "LM":
            for j in range(16, 21):
                S[(w, tg, p, j)] = (v(f"{p}{j}Own"), v(f"{p}{j}X"))
names = {("light","a0"):"heavy",("light","a1"):"dark",("hard","a0"):"soft",("hard","a1"):"easy"}
for p in "LM":
    print(f"\n{'final token' if p=='L' else 'mention'}:  j=16..20   Own / X / share")
    means = []
    for j in range(16, 21):
        sh = [S[(w,tg,p,j)][1]/S[(w,tg,p,j)][0] for w in ["light","hard"] for tg in ["a0","a1"]]
        means.append(sum(sh)/4)
    for (w, tg), nm in names.items():
        print(f"  {nm:6s} " + "  ".join(f"{S[(w,tg,p,j)][0]:+.2f}/{S[(w,tg,p,j)][1]:+.2f}/{S[(w,tg,p,j)][1]/S[(w,tg,p,j)][0]:+.2f}" for j in range(16, 21)))
    print("  mean share " + "  ".join(f"j{j}:{m:+.2f}" for j, m in zip(range(16, 21), means)))
    falls = [means[i] - means[i+1] for i in range(4)]
    print("  falls " + "  ".join(f"{16+i}->{17+i}:{f:+.2f}" for i, f in enumerate(falls)) + f"  total {means[0]-means[-1]:+.2f}")
