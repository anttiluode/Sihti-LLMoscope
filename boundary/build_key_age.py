import sys, json
from pathlib import Path
from statistics import mean

B = Path(__file__).parent
P = B / "key_age_pairs.json"
if len(sys.argv) > 1:
    out = {}
    for file in sys.argv[1:]:
        d = json.load(open(file))
        print(d["spec_sha"])
        for w in ["light", "hard"]:
            a, b = [d["tasks"][w + "@pignore:a" + str(i)] for i in [0, 1]]
            assert a["status"] == b["status"] == "ok" and a["n"] == b["n"] == 24

            def bias(row):
                return (row["m0"] + row["m1"]) * 0.5

            dst = out.setdefault(w, {})
            for k in a["pairs"][0]:
                v = [bias(p[k]) - bias(q[k]) for p, q in zip(a["pairs"], b["pairs"])]
                if k in dst:
                    assert max(abs(x - y) for x, y in zip(dst[k], v)) < 0.001
                dst[k] = v
    P.write_text(json.dumps(out, indent=1))
data = json.loads(P.read_text())
for w, d in data.items():
    for k in d:
        if k.startswith(
            (
                "AR",
                "Read",
                "State",
                "Att",
                "Ten",
                "Rest",
                "Carry",
                "Via",
                "Check",
                "Joint",
            )
        ):
            delta = [x - y for x, y in zip(d[k], d["clean"])]
            print(w, k, round(mean(delta), 4), sum(x > 0 for x in delta))

    if "Joint" in d:
        for x, y in [
            ("Check", "State13"),
            ("Ten", "H10"),
            ("Earlier", "State12"),
            ("All", "Att13"),
        ]:
            assert max(abs(a - b) for a, b in zip(d[x], d[y])) < 0.001
        inter = [
            j - e - a + c
            for j, e, a, c in zip(d["Check"], d["Carry"], d["All"], d["clean"])
        ]
        print(w, "interaction", mean(inter), sum(x > 0 for x in inter))
        print(
            w,
            "heads",
            sorted(
                [
                    (round(mean(d["H" + str(i)]) - mean(d["clean"]), 4), i)
                    for i in range(16)
                ],
                reverse=True,
            ),
        )

template = B / "key_age.template.html"
if template.exists():
    (B / "key_age.html").write_text(
        template.read_text(encoding="utf-8-sig").replace("PAYLOAD", json.dumps(data)),
        encoding="utf8",
    )
