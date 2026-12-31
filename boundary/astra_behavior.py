"""Matched wording transfer control. Observational. CUDA, run from root with model snapshot argument."""

from astra_geometry import words, styles, t, json, load, norm, forward, enc, one, B
from pathlib import Path
import ast


def literal(file, name):
    return ast.literal_eval(
        next(
            n.value
            for n in ast.parse(Path(file).read_text()).body
            if hasattr(n, "targets") and n.targets[0].id == name
        )
    )


frames = literal("study.py", "frames")
templates = styles + literal(B / "astra_controls.py", "more")
families = dict(
    light=["weight", "brightness"],
    hard=["texture", "difficulty"],
    old=["age", "novelty"],
    hot=["temperature", "taste"],
    rich=["wealth", "flavor"],
)
ids = []
ans = []
for h in templates:
    for j, (w, cues) in enumerate(families.items()):
        for f in frames:
            for p in ["", "Now "]:
                for a in words[j * 2 : j * 2 + 2]:
                    for c in cues:
                        row = enc(
                            h + " " + a + ". " + p + f.replace("light", w).format(c)
                        )
                        assert row[4] == one(a)
                        ids.append(row)
                        ans.append(j)
n = max(map(len, ids))
X = t.tensor([z + [0] * (n - len(z)) for z in ids])
print(X.shape, flush=True)
for j, x in forward(X, chunk=32):
    if j % 5 == 0:
        print(j, t.cuda.max_memory_allocated(), flush=True)
u = (
    load("model.embed_tokens.weight")[[one(w) for w in words]]
    .float()
    .cuda()
    .reshape(5, 2, -1)
)
h = norm(x[t.arange(len(ids)), [len(z) - 1 for z in ids]].cuda(), "model.norm")
m = ((u[:, 0] - u[:, 1])[ans] * h).sum(1).reshape(len(templates), 5, 24, 2, 2)
g = m.mean(-1)
g = g[:, :, :, 0] - g[:, :, :, 1]
print(g.mean(2))
errors = []
for j, w in enumerate(families):
    d = json.loads((B / f"common_{w}.out.json").read_text())["tasks"]
    for i, style in [(0, "pnote"), (1, "pignore"), (3, "pdrop"), (5, "noise")]:
        for k in [0, 1]:
            a = d[f"{w}@{style}:a{k}"]
            y = m[i, j, :, k].mean(0)
            errors.extend(
                [
                    abs(y.mean().item() - a["bias_clean"]),
                    abs((y[0] - y[1]).item() / 2 - a["C_clean"]),
                ]
            )
print("max error", max(errors))
assert max(errors) < 0.001
(B / "astra_behavior.json").write_text(
    json.dumps(
        dict(
            templates=templates,
            families=list(families),
            gap=g.tolist(),
            margins=m.tolist(),
            error=max(errors),
        ),
        allow_nan=False,
    )
)
