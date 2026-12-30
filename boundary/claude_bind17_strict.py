"""Claude: strict boundary decomposition of block-17 binding (bind17_strict specs)."""
import json, sys
B = sys.argv[1]; R = {}
names = {("light","a0"):"heavy",("light","a1"):"dark",("hard","a0"):"soft",("hard","a1"):"easy"}
runs = ["X17", "XFr", "XmA", "XmH13", "XmH1", "XmH12", "XmH0", "B0"]
for tg in ["a0", "a1"]:
    d = json.load(open(f"{B}/bind17_strict_{tg}.out.json", encoding="utf-8")); sg = 1 if tg == "a0" else -1
    for w in ["light", "hard"]:
        t = d["tasks"][f"{w}@pignore:{tg}"]; b0 = t["bias_clean"]
        v = lambda r: sg * ((t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2 - b0)
        own = v("Own17"); R[names[(w, tg)]] = {r: v(r) / own for r in runs} | {"Own17": own}
print("share       " + " ".join(f"{r:>6}" for r in runs) + "   Own17")
for nm, s in R.items(): print(f"{nm:10s} " + " ".join(f"{s[r]:+6.2f}" for r in runs) + f"   {s['Own17']:+.2f}")
mean = {r: sum(R[n][r] for n in R) / 4 for r in runs}
print("MEAN       " + " ".join(f"{mean[r]:+6.2f}" for r in runs))
x = mean["X17"]
print("restoration vs X17: " + " ".join(f"{r} {mean[r]-x:+.2f}" for r in runs[2:]))
print(f"MLP write by difference: (B0 - X17) - (XmA - X17) = {mean['B0']-mean['XmA']:+.2f}")
