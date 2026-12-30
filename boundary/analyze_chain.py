import json, sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "chain.json"))
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
drop = lambda r, v: 1 - v / r["C_clean"]
KEYS = ["TE", "TE_op", "TE_rest", "IE_20", "DE_20", "IE_22", "IE_both", "DE_both",
        "IE_r19", "DE_r19", "DE_r17", "E20"]

print("Drop of C (% of C_clean). TE = erase L17H12 everywhere. IE_x: clean run with x taken from the")
print("TE run (mediated share). DE_x: TE run with x restored to clean (what remains without x).")
print(f"{'task':16} {'n':>3} " + "".join(f"{k:>8}" for k in KEYS))
for k, rows in d.items():
    print(f"{k:16} {len(rows):3} " + "".join(f"{100*mean([drop(r, r[q]) for r in rows]):8.1f}" for q in KEYS))

print("\nShare of TE mediated (IE/TE) and remaining (DE/TE)")
print(f"{'task':16} {'op-pos':>7} {'rest':>7} {'H6+12':>7} {'H15@22':>7} {'both':>7} {'r19@op':>7} | {'DE20':>6} {'DEboth':>6} {'DEr19':>6}")
for k, rows in d.items():
    te = mean([drop(r, r["TE"]) for r in rows])
    f = lambda q: mean([drop(r, r[q]) for r in rows]) / te
    print(f"{k:16} {f('TE_op'):7.2f} {f('TE_rest'):7.2f} {f('IE_20'):7.2f} {f('IE_22'):7.2f} {f('IE_both'):7.2f} {f('IE_r19'):7.2f} | {f('DE_20'):6.2f} {f('DE_both'):6.2f} {f('DE_r19'):6.2f}")

print("\nPER POSITION, counted from the end (0 = last token). Row 1: drop from erasing L17H12 at that")
print("position only. Row 2: drop from transplanting the TE-run residual at that position after block 19.")
print("Tokens shown from the first pair; c = cue, o = operand.")
for k, rows in d.items():
    K = min(r["n"] - r["cue"] for r in rows)
    r0 = rows[0]
    lab = []
    for b in range(K - 1, -1, -1):
        i = r0["n"] - 1 - b
        tag = "c" if i == r0["cue"] else ("o" if i == r0["op"] else "")
        lab.append((r0["tokens"][i].strip()[:6] + tag)[:8])
    pe = [mean([drop(r, r["pos_TE"][r["n"] - 1 - b]) for r in rows]) for b in range(K - 1, -1, -1)]
    pi = [mean([drop(r, r["pos_IE19"][r["n"] - 1 - b]) for r in rows]) for b in range(K - 1, -1, -1)]
    print(f"\n{k}  (TE {100*mean([drop(r, r['TE']) for r in rows]):.1f}%)")
    print("   tok " + "".join(f"{x:>8}" for x in lab))
    print("  E17@ " + "".join(f"{100*x:8.1f}" for x in pe))
    print("  r19@ " + "".join(f"{100*x:8.1f}" for x in pi))

print("\nPER HEAD mediation, blocks 18-25: clean run with one head's output from the TE run.")
print("Top 8 heads by drop, as % of C_clean (TE for scale).")
for k, rows in d.items():
    hs = sorted(((mean([drop(r, r["head_IE"][key]) for r in rows]), key) for key in rows[0]["head_IE"]), reverse=True)[:8]
    print(f"{k:16} TE {100*mean([drop(r, r['TE']) for r in rows]):5.1f} | " + "  ".join(f"L{key.replace(':', 'H')} {100*v:.1f}" for v, key in hs))
