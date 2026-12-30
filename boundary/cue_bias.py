"""Run from repo root. FP32 CPU, right padding only. Cue-free and cue-conditioned forced choices."""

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
    prompts = [
        "The opposite of WORD is",
        "The opposite of WORD is usually",
        "An antonym of WORD is",
        "An opposite of WORD is",
        "What is the opposite of WORD? Answer:",
        "Give the opposite of WORD. Answer:",
    ]
    cases = [("bare", p.replace("WORD", word)) for p in prompts]
    cases += [
        (c, (p + f).replace("light", word).format(c))
        for f in frames
        for p in ["", "Now "]
        for c in cues + ["something"]
    ]
    seq = [ids(s) for c, s in cases]
    last = torch.tensor([len(z) - 1 for z in seq])
    x = torch.tensor([z + [0] * (int(last.max()) + 1 - len(z)) for z in seq])
    out = m.model(input_ids=x, use_cache=False, output_hidden_states=True)
    u = m.lm_head.weight[[one(w) for w in ans]]
    margins = []
    for j, h in enumerate(out.hidden_states[1:]):
        y = h[torch.arange(len(seq)), last]
        if j < 27:
            y = m.model.norm(y)
        margins.append((y @ u.T).diff(dim=1).neg().flatten())
    assert len(margins) == 28
    for (cue, p), v in zip(cases, torch.stack(margins, 1).tolist()):
        rows.append(dict(word=word, cue=cue, prompt=p, margin=v))
    del out
Path("boundary/cue_bias.json").write_text(json.dumps(rows, allow_nan=False))
