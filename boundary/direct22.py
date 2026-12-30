"""Run from repo root. FP32 CPU, right padding only. Compare against h14_h15_swap.spec ledger."""

import sys, json, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import frames

torch.set_num_threads(5)
torch.set_grad_enabled(False)
t = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(
    sys.argv[1],
    local_files_only=True,
    dtype=torch.float32,
    device_map={"": "cpu"},
    attn_implementation="eager",
    use_kernels=False,
).eval()
print("loaded")


def ids(s):
    return t.encode(s, add_special_tokens=False)


def one(s):
    (i,) = ids(" " + s)
    return i


seq = []
ops = []
answers = []
for w, cues, ans in [
    ("light", ["weight", "brightness"], ["heavy", "dark"]),
    ("hard", ["texture", "difficulty"], ["soft", "easy"]),
]:
    for f in frames:
        for p in ["", "Now "]:
            for c in cues:
                z = ids(p + f.replace("light", w).format(c))
                seq.append(z)
                ops.append(z.index(one(w)))
                answers.append(list(map(one, ans)))
N = len(seq)
i = torch.arange(N)
op = torch.tensor(ops)
last = torch.tensor([len(z) - 1 for z in seq])
x = torch.tensor([z + [0] * (int(last.max()) + 1 - len(z)) for z in seq])


def erase(mod, args):
    z = args[0].clone()
    a = z[N + i, op, 12 * 128 : 13 * 128]
    z[N + i, op, 12 * 128 : 13 * 128] = (
        a.reshape(-1, 2, 128).mean(1).repeat_interleave(2, 0)
    )
    return (z,)


cache = {}


def value(mod, args, out):
    cache["v"] = out[:, :, 7 * 128 : 8 * 128].clone()


def att(mod, args, out):
    cache["a"] = out[1][:N].clone()


def residual(mod, args):
    cache["r"] = args[0][i, last].clone()


L = m.model.layers
L[17].self_attn.o_proj.register_forward_pre_hook(erase)
a = L[22].self_attn
a.v_proj.register_forward_hook(value)
a.register_forward_hook(att)
m.model.norm.register_forward_pre_hook(residual)
m.model(input_ids=x.repeat(2, 1), use_cache=False, output_attentions=True)
print("captured")
norm = m.model.norm
r = cache["r"]
u = m.lm_head.weight[torch.tensor(answers)]
d = u[:, 0] - u[:, 1]


def pair(vec):
    return (vec[::2] - vec[1::2]) / 2


def margin(z):
    return pair((norm(z) * d).sum(1))


C = margin(r)


def fixed(z):
    return pair(
        (z * norm.weight * d).sum(1)
        * torch.rsqrt(r.square().mean(1) + norm.variance_epsilon)
    )


out = {}
for pos, idx in [("L", last), ("O", op)]:
    dv = cache["v"][N + i, idx] - cache["v"][i, idx]
    for h in [14, 15]:
        delta = dv @ a.o_proj.weight[:, 128 * h : 128 * (h + 1)].T
        for q in [14, 15]:
            z = delta * cache["a"][i, q, last, idx, None]
            name = f"a{q}W{h}_{pos}"
            out[name] = {
                "unit": -fixed(delta) / C,
                "direct": -fixed(z) / C,
                "renorm": (C - margin(r + z)) / C,
            }
rows = []
for j in range(len(C)):
    rows.append(
        dict(
            task="light" if j < 24 else "hard",
            pair=j % 24,
            clean=float(C[j]),
            runs={k: {s: float(v[j]) for s, v in vs.items()} for k, vs in out.items()},
        )
    )
Path("boundary/direct22.json").write_text(json.dumps(rows, indent=1, allow_nan=False))
