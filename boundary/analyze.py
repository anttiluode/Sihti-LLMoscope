import json, sys, statistics as st

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "boundary.json"))
ctl = json.load(open("../controls.json"))
mean = lambda xs: sum(xs) / len(xs)
med = st.median
L_ALL = [str(L) for L in range(5, 28)]


def suf(sl):
    return sl["mid"] + sl["last"]


for word, rows in d["pairs"].items():
    n = len(rows)
    print(f"\n================ {word}  ({n} pairs)")
    Cc, Cw = mean([r["C_clean"] for r in rows]), mean([r["C_withheld"] for r in rows])
    print(f"C clean {Cc:.3f}  withheld {Cw:.3f}  gap {Cc-Cw:.3f}")

    # --- validation against Astra's controls.json (end=19 rows)
    ans = {"light": "heavy", "hard": "soft"}[word]
    ref = [r for r in ctl if r["config"]["answers"][0] == ans and r["config"]["end"] == 19]
    if ref and len(ref) == n:
        dc = max(abs(r["C_clean"] - (a["margin"][0][0] - a["margin"][0][1]) / 2) for r, a in zip(rows, ref))
        dw = max(abs(r["C_withheld"] - (a["margin"][1][0] - a["margin"][1][1]) / 2) for r, a in zip(rows, ref))
        print(f"check vs controls.json: max |dC_clean| {dc:.2e}  max |dC_withheld| {dw:.2e}")
    # chain rule checks
    e1 = max(abs(r["jvp_dC"] - suf(r["slope"]["5"]["full"])) for r in rows)
    e2 = max(abs(r["geo"][L]["suffix"]["gT"] - r["jvp_dC"]) for r in rows for L in L_ALL)
    e3 = max(
        abs((suf(r["slope"][str(L)]["full"]) + r["slope"][str(L)]["full"]["cue"])
            - (suf(r["slope"][str(L + 1)]["full"]) + r["slope"][str(L + 1)]["full"]["cue"])
            - sum(r["path"][str(L + 1)][p][q] for p in ["q", "k", "v", "mlp"] for q in ["cue", "mid", "last"]))
        for r in rows for L in range(5, 27))
    print(f"chain checks: jvp vs slope5 {e1:.1e}; gT const {e2:.1e}; path telescoping {e3:.1e}")

    print("\nSLOPE PROFILE  dC/dg returning frozen r after block L (mean over pairs)")
    print(" L   suffix   mid     last    cue   | fast   middle  slow (suffix) | x16 lin vs real (suffix)")
    for L in L_ALL:
        s = [r["slope"][L] for r in rows]
        fs = mean([suf(x["full"]) for x in s])
        line = f"{L:>2} {fs:7.4f} {mean([x['full']['mid'] for x in s]):7.4f} {mean([x['full']['last'] for x in s]):7.4f} {mean([x['full']['cue'] for x in s]):7.4f} |"
        line += " ".join(f"{mean([suf(x[b]) for x in s]):7.4f}" for b in ["fast", "middle", "slow"])
        if "finite" in rows[0] and f"out{L}:suffix:x16" in rows[0]["finite"]:
            real = mean([r["finite"][f"out{L}:suffix:x16"] - r["finite"]["withheld"] for r in rows])
            line += f" | {16*fs:6.3f} {real:6.3f}"
        print(line)

    print("\nWHERE THE SLOPE IS SPENT: block j's reads of r, path-local slope (mean); total(j-1)-total(j)")
    print(" j    drop  |  q_mid   q_last  k_mid   k_last  v_mid   v_last  mlp_mid mlp_last | cue(all)")
    for j in range(6, 28):
        J = str(j)
        P = [r["path"][J] for r in rows]
        drop = mean([suf(r["slope"][str(j - 1)]["full"]) - suf(r["slope"][J]["full"]) for r in rows])
        cells = [mean([p[a][b] for p in P]) for a in ["q", "k", "v", "mlp"] for b in ["mid", "last"]]
        cue = mean([sum(p[a]["cue"] for a in p) for p in P])
        print(f"{j:>2} {drop:7.4f} | " + " ".join(f"{c:7.4f}" for c in cells) + f" | {cue:7.4f}")

    print("\nGEOMETRY (suffix unless noted; medians)")
    print(" L  |g|mid  |g|last  |g||x| mid  last | cos(g,r) cos(g,T) cos(g,D) | cos(r,D) cos(T,D) nonlin  nonlin_last | gD/gap")
    for L in L_ALL:
        G = [r["geo"][L] for r in rows]
        f = lambda k, w="suffix": med([g[w][k] for g in G])
        gd = med([r["geo"][L]["suffix"]["gD"] / r["gap"] for r in rows])
        print(f"{L:>2} {f('gnorm','mid'):7.4f} {f('gnorm','last'):7.4f} {f('rel','mid'):7.2f} {f('rel','last'):7.2f} | "
              f"{f('cos_g_r'):7.3f} {f('cos_g_T'):7.3f} {f('cos_g_D'):7.3f} | {f('cos_r_D'):7.3f} {f('cos_T_D'):7.3f} {f('nonlin'):6.3f} {f('nonlin','last'):6.3f} | {gd:5.2f}")

    if "finite" in rows[0]:
        print("\nFINITE RETURNS: mean (C - C_withheld) / gap, and pairs with C > half-gap recovered")
        keys = [k for k in rows[0]["finite"] if k != "withheld"]
        for k in keys:
            fr = [(r["finite"][k] - r["finite"]["withheld"]) / r["gap"] for r in rows]
            print(f"  {k:22s} {mean(fr):6.3f}   n>0.5: {sum(x > .5 for x in fr):2d}")

# ---------------- alpha
if d.get("alpha"):
    print("\n================ ALPHA (Gurnee-style mixture at cue)")
    for name, rows in d["alpha"].items():
        rows = [r for r in rows if r]
        print(f"\n{name}: {len(rows)} trials.  median steepness = max dShare/dAlpha (linear=1, step=20)")
        for pos in ["cue", "last"]:
            out = []
            for l in range(29):
                st_ = []
                mid = []
                for r in rows:
                    s = r[pos][l]
                    st_.append(max((s[k + 1] - s[k]) * 20 for k in range(20)))
                    mid.append(sum(1 for v in s[5:16] if 0.2 < v < 0.8) / 11)
                out.append((med(st_), mean(mid)))
            print(f"  {pos:4s} steep: " + " ".join(f"{o[0]:4.1f}" for o in out))
            print(f"  {pos:4s} mid%:  " + " ".join(f"{o[1]*100:4.0f}" for o in out))
        if "margin" in rows[0]:
            m = [mean([r["margin"][k] for r in rows]) for k in range(21)]
            stp = med([max((r["margin"][k + 1] - r["margin"][k]) for k in range(20)) /
                       max(1e-9, (r["margin"][-1] - r["margin"][0]) / 20) for r in rows])
            print("  margin(alpha) mean: " + " ".join(f"{v:5.2f}" for v in m))
            print(f"  output steepness (median, linear=1): {stp:.2f}")
