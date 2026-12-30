import torch, json, sys
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT = "When we talk about {}, the opposite of light is"
MODES = [
    "clean",
    "hold",
    "frozen",
    "scaled",
    "random",
    "invert",
    "swap",
    "attention",
    "mlp",
    "frozen+A",
    "frozen+M",
    "last",
    "evolving",
]


def norm(x):
    return x.norm(dim=-1, keepdim=True)


def unit(x):
    return x / norm(x).clamp_min(1e-12)


class Scope:
    def __init__(self):
        opts = dict(local_files_only=True, revision=REV)
        self.t = AutoTokenizer.from_pretrained(MODEL, **opts)
        self.m = AutoModelForCausalLM.from_pretrained(
            MODEL,
            **opts,
            dtype=torch.float32,
            device_map={"": 0},
            attn_implementation="eager",
            use_kernels=False,
        ).eval()

    @torch.inference_mode()
    def run(
        self,
        prompt=DEFAULT,
        cues=("weight", "brightness"),
        answers=("heavy", "dark"),
        start=5,
        end=15,
        region="suffix",
        bands=(1, 1, 1),
        gain=1.0,
        source="pair",
        sweep=False,
        detail=True,
        controls=False,
        head=0,
    ):
        cfg = locals().copy()
        del cfg["self"]
        assert (
            0 <= start <= end < 28
            and len(cues) == len(answers) == 2
            and len(bands) == 3
        )
        assert source in ("pair", "state", "attention", "mlp") and all(
            0 <= x <= 2 for x in bands
        )
        enc = lambda s: self.t.encode(s, add_special_tokens=False)
        strings = [prompt.replace("{}", w) for w in cues]
        ids = [enc(s) for s in strings]
        n = len(ids[0])
        if not 1 <= n <= 96 or n != len(ids[1]):
            raise ValueError("Use equal lengths, 1–96 tokens")
        dif = [i for i, (a, b) in enumerate(zip(*ids)) if a != b]
        if source == "pair" and len(dif) != 1:
            raise ValueError("Pair mode requires one differing token")
        c = dif[0] if dif else 0
        idx = [enc(" " + a) for a in answers]
        if any(len(i) != 1 for i in idx):
            raise ValueError("Each answer with leading space must be one token")
        W = self.m.lm_head.weight[[i[0] for i in idx]]
        modes = MODES.copy()
        if sweep:
            modes += [f"{k}{i}" for i in range(start + 1, end + 1) for k in "AM"]
        if controls:
            modes += ["negative", "x4", "x8", "x16", "x32", "x64"]
        assert 0 <= head < 16 and 0 <= gain <= 64
        b = len(modes)
        mask = torch.zeros(n, 1, device="cuda")
        if isinstance(region, list):
            lo, hi = region
            assert 0 <= lo <= hi < n
            mask[lo : hi + 1] = 1
        else:
            mask[
                {
                    "suffix": slice(c + 1, None),
                    "cue": c,
                    "last": -1,
                    "all": slice(None),
                }[region]
            ] = 1
        data = {}
        traces = []
        hooks = []
        routes = []
        neurons = []

        def record(x, write):
            d = x[:1] - x
            margin = self.m.model.norm(x[:, :, -1]) @ W.T
            traces.append(
                torch.cat(
                    [
                        margin[..., 0:1] - margin[..., 1:2],
                        norm(d).squeeze(-1),
                        norm(write - write[:1]).squeeze(-1),
                        norm(write).squeeze(-1),
                    ],
                    -1,
                )
            )

        def att(mod, args, out):
            data["a"] = out.view(b, 2, n, -1)

        def route(mod, args, out):
            if detail:
                routes.append(out[1][:, head].view(b, 2, n, n))

        def peak(mod, args):
            if detail:
                neurons.append(args[0].abs().argmax(-1).view(b, 2, n))

        def mid(mod, args):
            if detail:
                record(args[0].view(b, 2, n, -1), data["a"])

        def mlp(mod, args, out):
            data["m"] = out.view(b, 2, n, -1)

        def block(i):
            def after(mod, args, out):
                x = (out[0] if isinstance(out, tuple) else out).view(b, 2, n, -1)
                if i == start:
                    z = {
                        "pair": x[0] - x[0].mean(0),
                        "state": x[0],
                        "attention": data["a"][0],
                        "mlp": data["m"][0],
                    }[source]

                    def avg(k):
                        return (
                            sum(
                                z[:, (torch.arange(n, device="cuda") - j).clamp_min(0)]
                                for j in range(k)
                            )
                            / k
                        )

                    a2, a8 = avg(2), avg(8)
                    r = mask * (
                        bands[0] * (z - a2) + bands[1] * (a2 - a8) + bands[2] * a8
                    )
                    x[1:].sub_(r)
                    data.update(r=r, A=torch.zeros_like(r), M=torch.zeros_like(r))
                if start < i <= end:
                    for k in "AM":
                        w = data[k.lower()]
                        delta = w[0] - w[1]
                        data[k] += delta
                        if sweep:
                            data[k + str(i)] = delta
                if i == end:
                    r, A, M = data["r"], data["A"], data["M"]
                    D = x[0] - x[1]
                    last = torch.zeros_like(D)
                    last[:, -1] = D[:, -1]
                    random = torch.randn(
                        r.shape,
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(7),
                    )
                    patches = [
                        r,
                        unit(r) * norm(D),
                        unit(random) * norm(D) * (norm(r) > 0),
                        -r,
                        r.flip(0),
                        A,
                        M,
                        r + A,
                        r + M,
                        last,
                        D,
                    ]
                    if sweep:
                        patches.extend(
                            data[m]
                            for m in modes[len(MODES) : len(MODES) + 2 * (end - start)]
                        )
                    if controls:
                        patches.extend(
                            [-unit(r) * norm(D)] + [v * r for v in (4, 8, 16, 32, 64)]
                        )
                    data["check"] = torch.stack(
                        [
                            (D - r - A - M).norm() / D.norm().clamp_min(1e-10),
                            r.norm(),
                            A.norm(),
                            M.norm(),
                            D.norm(),
                            (unit(A.flatten()) * unit(M.flatten())).sum(),
                        ]
                    )
                    x[2:].add_(torch.stack(patches) * gain)
                if detail:
                    record(x, data["m"])

            return after

        for i, l in enumerate(self.m.model.layers):
            hooks.extend(
                [
                    l.self_attn.register_forward_hook(route),
                    l.mlp.down_proj.register_forward_pre_hook(peak),
                    l.self_attn.o_proj.register_forward_hook(att),
                    l.post_attention_layernorm.register_forward_pre_hook(mid),
                    l.mlp.register_forward_hook(mlp),
                    l.register_forward_hook(block(i)),
                ]
            )
        try:
            h = self.m.model(
                input_ids=torch.tensor(ids, device="cuda").repeat(b, 1),
                use_cache=False,
                output_attentions=detail,
            ).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        log = self.m.lm_head(h[:, -1]).view(b, 2, -1)
        margin = log[..., [j[0] for j in idx]]
        top = log.topk(4).indices.cpu().tolist()
        result = dict(
            config=cfg,
            tokens=[[self.t.decode([v]) for v in row] for row in ids],
            modes=modes,
            check=data["check"].tolist(),
            margin=(margin[..., 0] - margin[..., 1]).tolist(),
            top=[[[self.t.decode([v]) for v in row] for row in pair] for pair in top],
        )
        if detail:
            result["routes"] = torch.stack(routes, 1).cpu().numpy().round(5).tolist()
            result["neurons"] = torch.stack(neurons, 1).tolist()
            result["trace"] = torch.stack(traces, 1).cpu().numpy().round(5).tolist()
        return result


if __name__ == "__main__":
    s = Scope()
    for line in sys.stdin:
        try:
            print(json.dumps(s.run(**json.loads(line)), allow_nan=False), flush=True)
        except Exception as e:
            print(json.dumps({"error": repr(e)}), flush=True)
