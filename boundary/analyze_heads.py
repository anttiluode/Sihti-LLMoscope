import json, sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "heads.json"))
b = json.load(open("boundary.json"))
mean = lambda xs: sum(xs) / len(xs)
NH = 16

for task, rows in d.items():
    rows = [r for r in rows if r]
    gap = mean([r["C_clean"] - r["C_withheld"] for r in rows])
    Cc = mean([r["C_clean"] for r in rows])
    print(f"\n================ {task}: {len(rows)} pairs, C_clean {Cc:.3f}, gap {gap:.3f}")
    if task in b["pairs"]:
        err = max(abs(sum(r["vread"]["20"]["mid"]["all"]) - p["path"]["20"]["v"]["mid"])
                  for r, p in zip(rows, b["pairs"][task]))
        print(f"check: sum over heads of block-20 V-read == boundary v_mid path: max err {err:.1e}")

    print("\nV-READ of withheld residue (mid positions) per head, mean slope x1000; blocks 16-23")
    print("blk  total |" + "".join(f"{h:>6}" for h in range(NH)))
    for j in range(16, 24):
        v = [mean([r["vread"][str(j)]["mid"]["all"][h] for r in rows]) for h in range(NH)]
        print(f"{j:>3} {1000*sum(v):6.1f} |" + "".join(f"{1000*x:6.1f}" for x in v))

    print("\nHEAD ERASURE in clean run (side-mean of one head's output): mean drop in C / C_clean, %")
    for d_ in ["all", "last"]:
        print(f"  positions: {d_}")
        print("blk |" + "".join(f"{h:>6}" for h in range(NH)))
        for j in range(10, 26):
            v = [mean([(r["C_clean"] - r["erase"][f"{j}:{h}:{d_}"]) / r["C_clean"] for r in rows]) for h in range(NH)]
            print(f"{j:>3} |" + "".join(f"{100*x:6.1f}" for x in v))

    allh = []
    for j in range(10, 26):
        for h in range(NH):
            allh.append((mean([(r["C_clean"] - r["erase"][f"{j}:{h}:all"]) / r["C_clean"] for r in rows]),
                         mean([(r["C_clean"] - r["erase"][f"{j}:{h}:last"]) / r["C_clean"] for r in rows]), j, h))
    allh.sort(reverse=True)
    print("\nTOP 10 heads by erasure drop (all positions), with last-only drop, attention mass from last token")
    for e_all, e_last, j, h in allh[:10]:
        if str(j) in rows[0]["vread"]:
            mc = mean([r["vread"][str(j)]["mass_cue"][h] for r in rows])
            mm = mean([r["vread"][str(j)]["mass_mid"][h] for r in rows])
            vr = mean([r["vread"][str(j)]["mid"]["all"][h] for r in rows])
            extra = f"  mass cue {mc:.2f} mid {mm:.2f}  Vread {1000*vr:6.1f}"
        else:
            extra = ""
        print(f"  L{j}H{h:<2} all {100*e_all:6.1f}%  last {100*e_last:6.1f}%{extra}")
