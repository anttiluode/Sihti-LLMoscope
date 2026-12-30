"""Claude: convergence of the final-token disposition across wordings (attitude_* specs)."""
import json, sys
B = sys.argv[1]
L = lambda f: json.load(open(f"{B}/{f}.out.json", encoding="utf-8"))
bias = lambda t, r=None: t["bias_clean"] if r is None else (t["runs"][r]["m0"] + t["runs"][r]["m1"]) / 2
def gap(d, w, st, r=None): return bias(d["tasks"][f"{w}@{st}:a0"], r) - bias(d["tasks"][f"{w}@{st}:a1"], r)
conv, od, on = L("attitude_conv"), L("attitude_own_drop"), L("attitude_own_noise")
for w in ["light", "hard"]:
    g0 = gap(conv, w, "pignore")
    T = {r: gap(conv, w, "pignore", r) - g0 for r in conv["tasks"][f"{w}@pignore:a0"]["runs"]}
    cg = {"pkeep": gap(od, w, "pkeep"), "pdrop": gap(od, w, "pdrop"), "hint": gap(on, w, "hint"), "noise": gap(on, w, "noise")}
    own = {"syn": gap(od, w, "pdrop", "OwnLast") - cg["pdrop"], "ind": gap(on, w, "noise", "OwnLast") - cg["noise"]}
    print(f"\n{w}: clean gaps pnote≈(pignore {g0:+.2f})  " + "  ".join(f"{k} {v:+.2f}" for k, v in cg.items()))
    print("  V0 switch keep−drop %+.2f   hint−noise %+.2f" % (cg["pkeep"] - cg["pdrop"], cg["hint"] - cg["noise"]))
    print("  T into pignore: " + "  ".join(f"{k} {v:+.2f}" for k, v in T.items()))
    print("  Own last swap: syn %+.2f  ind %+.2f" % (own["syn"], own["ind"]))
    print("  R_syn %.2f   R_ind %.2f" % ((T["FromKeep"] - T["FromDrop"]) / own["syn"], (T["FromHint"] - T["FromNoise"]) / own["ind"]))
