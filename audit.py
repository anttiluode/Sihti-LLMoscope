"""Audit captures and build the small offline study table. No GPU required."""

import json
from pathlib import Path

summary = {}
for file in ["study.json", "controls.json"]:
    rows = json.loads(Path(file).read_text())
    assert len(rows) == (144 if file == "study.json" else 240)
    for i in range(0, len(rows), 24):
        group = rows[i : i + 24]
        c = group[0]["config"]
        key = ("light" if "light" in c["prompt"] else "hard") + " · B" + str(c["end"])
        scores = {}
        for r in group:
            assert r["check"][0] < 1e-4
            assert (
                max(abs(a - b) for a, b in zip(r["margin"][0], r["margin"][12])) < 0.01
            )
            for name, (a, b), tops in zip(r["modes"], r["margin"], r["top"]):
                s = scores.setdefault(name, [0, 0])
                s[0] += int(a > 0 > b)
                s[1] += int([t[0].strip() for t in tops] == c["answers"])
        summary[key] = scores
        print(
            key,
            *(
                scores[m]
                for m in ["clean", "hold", "frozen", "scaled", "random", "last"]
            ),
        )
demo = json.loads(
    Path("demo.js").read_text().split("=", 1)[1].split(";const scores=")[0],
    parse_float=lambda x: round(float(x), 6),
)
for r in demo.values():
    assert len(r["trace"]) == 13 and len(r["trace"][0]) == 56
    assert len(r["neurons"][0]) == len(r["routes"][0]) == 28
    for branch in r["routes"]:
        for block in branch:
            for side in block:
                for i, row in enumerate(side):
                    assert abs(sum(row) - 1) < 0.001 and not any(row[i + 1 :])
Path("demo.js").write_text(
    "const captures="
    + json.dumps(demo, separators=(",", ":"))
    + ";const scores="
    + json.dumps(summary)
)
