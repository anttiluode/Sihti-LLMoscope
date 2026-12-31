"""CUDA, FP32, one projection at a time. Run from repo root with local Qwen3-1.7B snapshot path."""

import json, sys, torch as t, torch.nn.functional as F
from pathlib import Path
from safetensors import safe_open
from tokenizers import Tokenizer

t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32 = False
R = Path(sys.argv[1])
B = Path("boundary")
tok = Tokenizer.from_file(str(R / "tokenizer.json"))
files = {
    p.name: safe_open(str(p), framework="pt", device="cpu")
    for p in R.glob("*.safetensors")
}
index = json.loads((R / "model.safetensors.index.json").read_text())["weight_map"]


def load(k):
    return files[index[k]].get_tensor(k)


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def one(s):
    (i,) = enc(" " + s)
    return i


def norm(x, k):
    return (
        x
        * t.rsqrt(x.square().mean(-1, True) + 1e-6)
        * load(k + ".weight").float().cuda()
    )


def lin(x, k):
    if k not in weights:
        weights[k] = load(k + ".weight").float().cuda()
    return F.linear(x, weights[k])


weights = {}


def forward(ids, chunk=None):
    emb = load("model.embed_tokens.weight")
    x = emb[ids].float()
    if not chunk:
        x = x.cuda()
    b, n, _ = x.shape
    pos = t.arange(n, device="cuda").float()
    angles = pos[:, None] * (
        1 / (1000000 ** (t.arange(0, 128, 2, device="cuda").float() / 128))
    )
    ang = t.cat([angles, angles], -1)
    mask = t.full((n, n), float("-inf"), device="cuda").triu(1)

    def rot(y):
        return y * ang.cos() + t.cat([-y[..., 64:], y[..., :64]], -1) * ang.sin()

    for j in range(28):
        p = f"model.layers.{j}."
        a = p + "self_attn."

        def block(x):
            b = len(x)
            z = norm(x, p + "input_layernorm")

            def head(k):
                return lin(z, a + k + "_proj").view(b, n, -1, 128).transpose(1, 2)

            q = rot(norm(head("q"), a + "q_norm"))
            k = rot(norm(head("k"), a + "k_norm")).repeat_interleave(2, 1)
            v = head("v").repeat_interleave(2, 1)
            alpha = (q @ k.transpose(-1, -2) * 128**-0.5 + mask).softmax(-1)
            h = (alpha @ v).transpose(1, 2).reshape(b, n, -1)
            x = x + lin(h, a + "o_proj")
            z = norm(x, p + "post_attention_layernorm")
            x = x + lin(
                F.silu(lin(z, p + "mlp.gate_proj")) * lin(z, p + "mlp.up_proj"),
                p + "mlp.down_proj",
            )
            return x

        if chunk:
            for start in range(0, len(x), chunk):
                piece = x[start : start + chunk]
                piece.copy_(block(piece.cuda()))
            weights.clear()
        else:
            x = block(x)
            weights.clear()
        yield j, x


words = "heavy dark soft easy young new cold mild poor bland".split()
styles = [
    "Please note the word",
    "Please ignore the word",
    "Please keep the word",
    "Please drop the word",
    "Hint: the word",
    "Noise: the word",
]
seq = [enc(s + " " + w) for s in styles for w in words]
assert all(len(z) == 5 and z[-1] == one(w) for z, w in zip(seq, words * 6))
print(t.cuda.get_device_name(), t.cuda.mem_get_info())


def unit(x):
    return F.normalize(x, dim=-1)


def analyze(x):
    d = x[0] - x[1]
    c = unit(d) @ unit(d).T
    others = t.arange(10, device="cuda") // 2
    loo = (others[:, None] != others[None, :]).float() @ d / 8

    def cosine(y):
        return (unit(loo) * unit(y)).sum(1)

    eig = t.linalg.eigvalsh(d @ d.T).flip(0)
    return dict(
        cos=c.tolist(),
        energy=(eig / eig.sum()).tolist(),
        common=float(d.mean(0).square().sum() / d.square().sum(1).mean()),
        loo=cosine(d).tolist(),
        keep=cosine(x[2] - x[3]).tolist(),
        hint=cosine(x[4] - x[5]).tolist(),
        lex=cosine(x[1] - x[1].roll(1, 0)).tolist(),
        norm=d.norm(dim=-1).tolist(),
        mean_norm=loo.norm(dim=-1).tolist(),
    )


if __name__ == "__main__":
    rows = []
    for j, x in forward(t.tensor(seq)):
        r = analyze(x[:, 4].view(6, 10, -1))
        rows.append(r)
        if j in [0, 5, 10, 12, 13, 16, 17, 20, 25, 27]:
            print(
                j,
                *(round(sum(r[k]) / 10, 3) for k in ["loo", "keep", "hint"]),
                round(r["energy"][0], 3),
            )
        if j == 16:
            t.save(x[:, 4].detach().cpu().contiguous(), B / "astra_geometry16.pt")
    (B / "astra_geometry.json").write_text(
        json.dumps(dict(words=words, layers=rows), allow_nan=False)
    )
    print("peak", t.cuda.max_memory_allocated())
