"""Run from repo root. FP32 CPU, right padding only. Matched Note and Ignore traces."""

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


rows = []
for word, ans, cues in [
    ("light", ["heavy", "dark"], ["weight", "brightness"]),
    ("hard", ["soft", "easy"], ["texture", "difficulty"]),
]:
    # Order: frame, instruction, mentioned answer, sense.
    seq = []
    for f in frames:
        for p in ["", "Now "]:
            for verb in ["Note", "Ignore"]:
                for a in ans:
                    for c in cues:
                        z = ids(
                            f"{verb} the word {a}. "
                            + p
                            + f.replace("light", word).format(c)
                        )
                        assert z[3] == one(a)
                        seq.append(z)
    assert all(
        x[1:] == y[1:] for i, x in enumerate(seq) if i % 8 < 4 for y in [seq[i + 4]]
    )
    last = torch.tensor([len(z) - 1 for z in seq])
    x = torch.tensor([z + [0] * (int(last.max()) + 1 - len(z)) for z in seq])
    u = m.lm_head.weight[[one(w) for w in ans]]
    margins = []
    weights = []
    for sl in [slice(0, 96), slice(96, None)]:
        out = m.model(
            input_ids=x[sl],
            use_cache=False,
            output_hidden_states=True,
            output_attentions=True,
        )
        a = []
        b = []
        for j, h in enumerate(out.hidden_states[1:]):
            y = h[torch.arange(96), last[sl]]
            if j < 27:
                y = m.model.norm(y)
            a.append((y @ u.T).diff(dim=1).neg().flatten())
            b.append(out.attentions[j][torch.arange(96), :, last[sl], 3])
        margins.append(torch.stack(a, 1))
        weights.append(torch.stack(b, 1))
        del out
    margins = torch.cat(margins).reshape(24, 2, 2, 2, 28)
    gap = margins.mean(3)
    weights = torch.cat(weights).reshape(24, 2, 2, 2, 28, 16)
    rows.append(
        dict(
            word=word,
            gap=(gap[:, :, 0] - gap[:, :, 1]).tolist(),
            attention=weights.mean((0, 2, 3)).tolist(),
        )
    )
    print(word, (gap[:, :, 0, -1] - gap[:, :, 1, -1]).mean(0))
    Path("boundary/frame_lens.json").write_text(json.dumps(rows, allow_nan=False))
