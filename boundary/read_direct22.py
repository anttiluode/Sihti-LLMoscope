import json
from pathlib import Path
import numpy as np

B = Path(__file__).parent
rows = json.loads((B / "direct22.json").read_text())
ledger = {
    (r["task"], r["run"]): r["rel"]
    for r in map(json.loads, (B / "map.jsonl").read_text().splitlines())
    if r["spec"] == "c18d8accee6c"
}
for w in ("light", "hard"):
    a = [r for r in rows if r["task"] == w]
    for k in a[0]["runs"]:
        v = np.array(
            [[r["runs"][k][f] * 100 for f in ("unit", "direct", "renorm")] for r in a]
        )
        base = {"a15W14": "B1", "a14W15": "B2"}.get(k.split("_")[0])
        end = 100 * ((ledger[w, base] if base else 1) - ledger[w, k])
        print(w, k, v.mean(0).round(3), (v > 0).sum(0), round(end, 3))
if (B / "cue_bias.json").exists():
    b = json.loads((B / "cue_bias.json").read_text())
    for w, cues in [
        ("light", ["weight", "brightness"]),
        ("hard", ["texture", "difficulty"]),
    ]:
        m = {
            c: np.array([r["margin"] for r in b if r["cue"] == c and r["word"] == w])
            for c in cues + ["bare", "something"]
        }
        for c, v in m.items():
            print(w, c, round(v[:, -1].mean(), 3), sum(v[:, -1] > 0), len(v))
        diff = (m[cues[0]] - m[cues[1]]) / 2
        print(
            "B16,17,22,27",
            diff.mean(0)[[16, 17, 22, 27]],
            (diff > 0).sum(0)[[16, 17, 22, 27]],
        )
        assert (
            max(abs(diff[:, -1] - [r["clean"] for r in rows if r["task"] == w])) < 0.001
        )

# Extract only the measured contrasts from the server's per-pair export.
export = B / "h14_h15_swap.out.json"
compact = B / "reference22.json"
if export.exists():
    d = json.loads(export.read_text())
    assert d["spec_sha"] == "c18d8accee6c"
    assert all(t["status"] == "ok" for t in d["tasks"].values())
    compact.write_text(
        json.dumps(
            {
                w: [{k: v["C"] for k, v in p.items()} for p in t["pairs"]]
                for w, t in d["tasks"].items()
            },
            indent=1,
        )
    )
ref = json.loads(compact.read_text())
ratio = []
sign = []
error = []
for r in rows:
    p = ref[r["task"]][r["pair"]]
    error.append(abs(r["clean"] - p["clean"]))
    for k, v in r["runs"].items():
        b = {"a15W14": "B1", "a14W15": "B2"}.get(k.split("_")[0], "clean")
        f = (p[b] - p[k]) / p["clean"]
        sign.append(
            np.sign(f)
            == np.sign(v["direct"])
            == np.sign(v["unit"])
            == np.sign(v["renorm"])
        )
        if b == "clean":
            ratio.append(f / v["direct"])
print(
    "max clean error",
    max(error),
    "matching signs",
    sum(sign),
    len(sign),
    "native gains",
    np.percentile(ratio, [0, 25, 50, 75, 100]),
    "amplified",
    sum(x > 1 for x in ratio),
)
