"""Build the Note / Ignore viewer from the checked ledger and CPU traces."""

import json
from pathlib import Path
import numpy as np

B = Path(__file__).parent
records = [json.loads(l) for l in (B / "map.jsonl").read_text().splitlines()]


def gaps(w, mode, spec):
    def bias(a):
        t = w + ("@" if not mode else "@ignore:") + a
        return {
            r["run"]: (r["m0"] + r["m1"]) / 2
            for r in records
            if r["task"] == t
            and r["spec"] == spec
            and r["status"] == "ok"
            and r["n"] == 24
        }

    a, b = bias("a0"), bias("a1")
    return {k: a[k] - b[k] for k in a}


data = {}
for r in json.loads((B / "frame_lens.json").read_text()):
    w = r["word"]
    data[w] = []
    for mode, spec in enumerate(["ab4b29bcded8", "89441bfe107b"]):
        m = gaps(w, mode, spec)
        g = gaps(w, mode, "99d66f3cbce3")
        lens = np.mean(r["gap"], 0)[mode].tolist()
        base = lens[-1]
        assert len(g) == 22 and len(m) == 28
        for j in [17, 25]:
            assert abs(m["Mute" + str(j)] - g["M" + str(j)]) < 0.001
        shift = {k: v - base for k, v in g.items()}
        print(
            w,
            mode,
            round(base, 3),
            [round(lens[j], 2) for j in [15, 16, 17, 20, 22, 24, 25, 26]],
        )
        print(
            [
                (k, round(v, 3))
                for k, v in shift.items()
                if not k.startswith("H") or abs(v) > 0.12
            ]
        )
        data[w].append(
            dict(
                lens=lens,
                att=r["attention"][mode],
                mute=[m["Mute" + str(j)] - base for j in range(28)],
                shift=shift,
            )
        )
assert len(data) == 2
html = (B / "frames.template.html").read_text(encoding="utf8")
(B / "frames.html").write_text(
    html.replace("PAYLOAD", json.dumps(data)), encoding="utf8"
)
