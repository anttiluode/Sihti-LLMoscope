import json

d1 = json.load(open("heads.json"))
d2 = json.load(open("heads2.json"))
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
NH = 16
tasks = {"light (ctx+opp)": d1["light"], "hard (ctx+opp)": d1["hard"], "capital": d1["capital"]}
tasks.update(d2["rows"])
WATCH = [(20, 6), (20, 12), (20, 7), (20, 13), (17, 0), (17, 12), (21, 2), (22, 15)]

print("SCREEN (clean C > 0.5 kept)")
for k, sc in d2["screen"].items():
    cs = [x[3] for x in sc if x[3] is not None]
    print(f"  {k:18} kept {sum(c > .5 for c in cs):2}/{len(sc):2}  mean C_clean {mean(cs):6.2f}")


def drop(rows, j, h, d="all"):
    return mean([(r["C_clean"] - r["erase"][f"{j}:{h}:{d}"]) / r["C_clean"] for r in rows])


print("\nERASURE drop of C (all positions, % of C_clean) for the watched heads")
print(f"{'task':18} {'n':>3} {'Cc':>6} {'gap%':>5} |" + "".join(f"{f'L{j}H{h}':>8}" for j, h in WATCH))
for k, rows in tasks.items():
    rows = [r for r in rows if r]
    if not rows:
        print(f"{k:18}   0"); continue
    Cc = mean([r["C_clean"] for r in rows])
    gap = mean([(r["C_clean"] - r["C_withheld"]) / r["C_clean"] for r in rows])
    print(f"{k:18} {len(rows):3} {Cc:6.2f} {100*gap:5.0f} |" + "".join(f"{100*drop(rows, j, h):8.1f}" for j, h in WATCH))

print("\nERASURE at the last position only")
for k, rows in tasks.items():
    rows = [r for r in rows if r]
    if rows:
        print(f"{k:18} |" + "".join(f"{100*drop(rows, j, h, 'last'):8.1f}" for j, h in WATCH))

print("\nBLOCK-20 V-READ (x1000): total and heads 6, 7, 12, 13, from suffix (mid) and from the cue position")
print(f"{'task':18} {'src':>4} {'total':>7} {'H6':>7} {'H7':>7} {'H12':>7} {'H13':>7}   (H6+H12)/total")
for k, rows in tasks.items():
    rows = [r for r in rows if r]
    for src in ["mid", "cue"]:
        if not rows:
            continue
        v = [mean([r["vread"]["20"][src]["all"][h] for r in rows]) for h in range(NH)]
        tot = sum(v)
        sh = (v[6] + v[12]) / tot if abs(tot) > 1e-9 else float("nan")
        print(f"{k:18} {src:>4} {1000*tot:7.1f} {1000*v[6]:7.1f} {1000*v[7]:7.1f} {1000*v[12]:7.1f} {1000*v[13]:7.1f}   {sh:6.2f}")

print("\nATTENTION from last token, block 20 (mass on cue / on suffix-mid), heads 6, 12, 13")
for k, rows in tasks.items():
    rows = [r for r in rows if r]
    if rows:
        s = "  ".join(f"H{h} {mean([r['vread']['20']['mass_cue'][h] for r in rows]):.2f}/{mean([r['vread']['20']['mass_mid'][h] for r in rows]):.2f}"
                      for h in (6, 12, 13))
        print(f"{k:18} {s}")

print("\nTOP 6 heads by erasure (all positions), blocks 10-25")
for k, rows in tasks.items():
    rows = [r for r in rows if r]
    if not rows:
        continue
    allh = sorted(((drop(rows, j, h), j, h) for j in range(10, 26) for h in range(NH)), reverse=True)[:6]
    print(f"{k:18} " + "  ".join(f"L{j}H{h} {100*e:.0f}" for e, j, h in allh))
