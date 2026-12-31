"""Run from repo root with local snapshot argument. Prefix-only for geometry, suffix for validation."""

from astra_geometry import (
    B,
    words,
    styles,
    seq,
    forward,
    load,
    norm,
    unit,
    t,
    json,
    enc,
    one,
)
from ast import parse, literal_eval
from pathlib import Path

frames = literal_eval(
    next(
        n.value
        for n in parse(Path("study.py").read_text()).body
        if hasattr(n, "targets") and n.targets[0].id == "frames"
    )
)
more = [
    "Please use the word",
    "Please skip the word",
    "Please remember the word",
    "Please forget the word",
    "Please note the term",
    "Please ignore the term",
    "Now note the word",
    "Now ignore the word",
    "Please note the box",
    "Please ignore the box",
    "Please read the word",
    "Please disregard the word",
]
extra = [enc(s + " " + w) for s in more for w in words]
assert all(len(z) == 5 and z[-1] == one(w) for z, w in zip(extra, words * len(more)))
verify = [
    enc("Please ignore the word heavy. " + p + f.format(c))
    for f in frames
    for p in ["", "Now "]
    for c in ["weight", "brightness"]
]
ids = verify + extra
n = max(map(len, ids))
X = t.tensor([z + [0] * (n - len(z)) for z in ids])
ref = t.load(B / "astra_geometry16.pt", map_location="cuda", weights_only=True).reshape(
    6, 10, -1
)
d = ref[0] - ref[1]
fam = t.arange(10, device="cuda") // 2
loo = (fam[:, None] != fam[None, :]).float() @ d / 8
out = {}
for j, x in forward(X):
    if j == 16:
        out["prefix_error"] = float((x[:48, 4] - ref[1, 0]).abs().max())
        a = x[48:, 4].reshape(-1, 10, 2048)
        for s in range(0, len(more), 2):
            delta = a[s] - a[s + 1]
            dots = (unit(delta) * unit(loo)).sum(1)
            projected = (delta * loo).sum(1) / loo.square().sum(1)
            out[more[s] + " vs " + more[s + 1]] = dict(
                cos=dots.tolist(), projection=projected.tolist()
            )
            print(more[s], float(dots.mean()), float(projected.mean()))
    if j == 17:
        # Extra suffixes do not contribute to the validation readout.
        print("validation through 27")
y = norm(x[:48][t.arange(48), [len(z) - 1 for z in verify]], "model.norm")
w = load("model.embed_tokens.weight")[[one("heavy"), one("dark")]].float().cuda()
m = (y @ w.T).diff(dim=1).neg().reshape(-1, 2).mean(0)
v = json.loads((B / "common_light.out.json").read_text())["tasks"]["light@pignore:a0"]
out["bias_error"] = abs(float(m.mean()) - v["bias_clean"])
out["contrast_error"] = abs(float((m[0] - m[1]) / 2) - v["C_clean"])
print({k: v for k, v in out.items() if k.endswith("error")})
assert max(out["bias_error"], out["contrast_error"], out["prefix_error"]) < 0.001
(B / "astra_controls.json").write_text(json.dumps(out, indent=1))
