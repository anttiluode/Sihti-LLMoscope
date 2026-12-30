"""Run from the repo root. Optional arguments: switch_i.json switch_n.json group_switch.json from /run?pairs."""

import json, sys, itertools
from pathlib import Path
from statistics import mean

B = Path(__file__).parent
P = B / "switch_pairs.json"
if len(sys.argv) > 1:
    assert len(sys.argv) == 4
    raw = {}
    for f in sys.argv[1:]:
        d = json.loads(Path(f).read_text())
        print(d["spec_sha"])
        for w in ["light", "hard"]:
            t = [a for k, a in sorted(d["tasks"].items()) if k.startswith(w + "@")]
            assert len(t) == 2 and all(r["status"] == "ok" and r["n"] == 24 for r in t)

            def bias(r):
                return (r["m0"] + r["m1"]) * 0.5

            dst = raw.setdefault(w, [])
            dst.append(
                {
                    k: [
                        bias(a[k]) - bias(b[k])
                        for a, b in zip(t[0]["pairs"], t[1]["pairs"])
                    ]
                    for k in t[0]["pairs"][0]
                }
            )
    P.write_text(json.dumps(raw, indent=1))
raw = json.loads(P.read_text())
output = {}
for w, (forward, reverse, groups) in raw.items():
    assert max(abs(x - y) for x, y in zip(groups["Group7"], reverse["clean"])) < 0.002
    assert max(abs(x - y) for x, y in zip(groups["clean"], forward["clean"])) < 0.002

    def shifts(d):
        return {k: mean(v) - mean(d["clean"]) for k, v in d.items()}

    f, r, g = map(shifts, (forward, reverse, groups))
    base = mean(forward["clean"])
    print(
        w,
        "base",
        base,
        "all",
        g["Group7"],
        "closure",
        max(abs(x - y) for x, y in zip(groups["Group7"], reverse["clean"])),
    )
    for d, src in [(f, forward), (r, reverse)]:
        print(
            [
                (k, round(d[k], 3), sum(x > y for x, y in zip(src[k], src["clean"])))
                for k in [
                    "Q",
                    "OnlyKM",
                    "OnlyKO",
                    "OnlyK",
                    "Route",
                    "Full",
                    "B17",
                    "B21",
                    "B22",
                    "B25",
                ]
            ]
        )
    vals = [0] + [g["Group" + str(i)] for i in range(1, 8)]
    shares = [0.0, 0.0, 0.0]
    for order in itertools.permutations(range(3)):
        mask = 0
        for i in order:
            nxt = mask | (1 << i)
            shares[i] += (vals[nxt] - vals[mask]) / 6
            mask = nxt
    print("shifts", {k: round(v, 3) for k, v in g.items()}, "shares", shares)
    assert abs(sum(shares) - vals[-1]) < 1e-6
    output[w] = dict(base=base, forward=f, reverse=r, groups=vals, shares=shares)
(B / "switch.html").write_text(
    (B / "switch.template.html")
    .read_text(encoding="utf-8-sig")
    .replace("PAYLOAD", json.dumps(output)),
    encoding="utf-8",
)
