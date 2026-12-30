"""Computational-boundary experiments on frozen Qwen3-1.7B.

Same pair protocol as ../scope.py: two prompts differ by one cue token; the
residue r = x5 - mean_sides(x5) is removed after block 5 at every position
after the cue ("withheld"). C = half the side contrast of
logit(answer0) - logit(answer1) at the last position, as in controls.json.

Per pair:
  clean pass      C_clean, clean block outputs, r
  gradient pass   withheld, zero probes at every block output and at the
                  q/k/v/mlp inputs of every later block -> dC/d(probe)
  JVP pass        forward-mode tangent of r through blocks 6..27 (T_L)
  finite pass     actual returns at gains 16/64 by position and by path

Alpha pass (separate): Gurnee-style embedding mixture at the cue position.
"""

import json, sys, time, argparse
import torch
import torch.autograd.forward_ad as fwAD
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "..")
from study import frames  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
START = 5
NL = 28
PATHS = ["q", "k", "v", "mlp"]
POS = ["cue", "mid", "last"]
BANDS = ["fast", "middle", "slow"]
TASKS = [
    ("light", ["weight", "brightness"], ["heavy", "dark"]),
    ("hard", ["texture", "difficulty"], ["soft", "easy"]),
]


def rms(x, ln):
    v = x.pow(2).mean(-1, keepdim=True)
    return ln.weight * (x * torch.rsqrt(v + ln.variance_epsilon))


def cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


class Rig:
    def __init__(self, device):
        opts = dict(local_files_only=True, revision=REV)
        self.dev = device
        self.t = AutoTokenizer.from_pretrained(MODEL, **opts)
        self.m = AutoModelForCausalLM.from_pretrained(
            MODEL, **opts, dtype=torch.float32, device_map={"": device},
            attn_implementation="eager", use_kernels=False,
        ).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.reset()
        self.hooks = []
        for j, l in enumerate(self.m.model.layers):
            self.hooks += [
                l.input_layernorm.register_forward_pre_hook(self._cap("x", j)),
                l.post_attention_layernorm.register_forward_pre_hook(self._cap("y", j)),
                l.self_attn.q_proj.register_forward_pre_hook(self._path("q", j, l.input_layernorm)),
                l.self_attn.k_proj.register_forward_pre_hook(self._path("k", j, l.input_layernorm)),
                l.self_attn.v_proj.register_forward_pre_hook(self._path("v", j, l.input_layernorm)),
                l.mlp.register_forward_pre_hook(self._path("mlp", j, l.post_attention_layernorm)),
                l.register_forward_hook(self._out(j)),
            ]

    def reset(self):
        self.add = {}        # (site, j) -> [B,T,d] additive tensor
        self.remove = None   # [B,T,d] subtracted after block START
        self.dual = None     # tangent injected after block START (JVP)
        self.rec = {}        # j -> block output (as produced)
        self.cur = {}

    def _cap(self, k, j):
        def f(mod, args):
            self.cur[(k, j)] = args[0]
        return f

    def _path(self, p, j, ln):
        def f(mod, args):
            a = self.add.get((p, j))
            if a is None:
                return None
            base = self.cur[("x" if p != "mlp" else "y", j)]
            return (rms(base + a, ln),)
        return f

    def _out(self, j):
        def f(mod, args, out):
            tup = isinstance(out, tuple)
            x = out[0] if tup else out
            if j == START and self.remove is not None:
                x = x - self.remove
            if j == START and self.dual is not None:
                x = fwAD.make_dual(x, self.dual)
            a = self.add.get(("out", j))
            if a is not None:
                x = x + a
            self.rec[j] = x
            return (x,) + tuple(out[1:]) if tup else x
        return f

    def forward(self, ids=None, embeds=None):
        kw = dict(use_cache=False)
        if embeds is not None:
            h = self.m.model(inputs_embeds=embeds, **kw).last_hidden_state
        else:
            h = self.m.model(input_ids=ids, **kw).last_hidden_state
        return self.m.lm_head(h[:, -1])

    # ---------------------------------------------------------------- pairs
    def pair(self, prompt, cues, answers, finite=True):
        enc = lambda s: self.t.encode(s, add_special_tokens=False)
        ids = [enc(prompt.replace("{}", w)) for w in cues]
        n = len(ids[0])
        assert n == len(ids[1])
        dif = [i for i, (a, b) in enumerate(zip(*ids)) if a != b]
        assert len(dif) == 1
        c = dif[0]
        aid = [enc(" " + a) for a in answers]
        assert all(len(a) == 1 for a in aid)
        aid = [a[0] for a in aid]
        dev = self.dev
        I = torch.tensor(ids, device=dev)
        T = torch.zeros(n, 1, device=dev)
        masks = {k: T.clone() for k in POS}
        masks["cue"][c] = 1
        masks["mid"][c + 1 : n - 1] = 1
        masks["last"][n - 1] = 1
        suffix = masks["mid"] + masks["last"]

        def contrast(logits):  # logits [V*2, vocab] -> [V]
            m = logits[:, aid[0]] - logits[:, aid[1]]
            m = m.view(-1, 2)
            return (m[:, 0] - m[:, 1]) / 2

        # clean
        self.reset()
        with torch.no_grad():
            Cc = float(contrast(self.forward(I))[0])
        clean = {j: v.detach().clone() for j, v in self.rec.items()}
        z = clean[START] - clean[START].mean(0, keepdim=True)  # [2,T,d]

        def avg(k):
            idx = (torch.arange(n, device=dev)[:, None] - torch.arange(k, device=dev)).clamp_min(0)
            return z[:, idx].mean(2)

        a2, a8 = avg(2), avg(8)
        bands = {"fast": z - a2, "middle": a2 - a8, "slow": a8}
        rem = z * suffix

        # gradient pass
        self.reset()
        self.remove = rem
        probes = {}
        for j in range(START, NL):
            probes[("out", j)] = torch.zeros_like(z, requires_grad=True)
        for j in range(START + 1, NL):
            for p in PATHS:
                probes[(p, j)] = torch.zeros_like(z, requires_grad=True)
        self.add = probes
        with torch.enable_grad():
            Cw_t = contrast(self.forward(I))[0]
            keys = list(probes)
            grads = torch.autograd.grad(Cw_t, [probes[k] for k in keys])
        G = dict(zip(keys, grads))
        Cw = float(Cw_t)
        wh = {j: v.detach().clone() for j, v in self.rec.items()}

        # JVP pass: tangent r (suffix) injected after block START
        self.reset()
        self.remove = rem
        with torch.no_grad(), fwAD.dual_level():
            self.dual = rem.clone()
            out = self.forward(I)
            jvp_C = float(contrast(fwAD.unpack_dual(out).tangent)[0])
            Tl = {j: fwAD.unpack_dual(v).tangent.clone() for j, v in self.rec.items() if j >= START}
        self.reset()

        gap = Cc - Cw
        res = dict(prompt=prompt, tokens=n, cue=c, C_clean=Cc, C_withheld=Cw, gap=gap,
                   jvp_dC=jvp_C)
        # slope profile: returning r at block output L
        slope = {}
        for L in range(START, NL):
            g = G[("out", L)]
            slope[L] = {
                b: {p: float((g * bands[b] * masks[p]).sum()) for p in POS} for b in BANDS
            }
            slope[L]["full"] = {p: float((g * z * masks[p]).sum()) for p in POS}
        res["slope"] = slope
        # path-local slopes (full r) at block j inputs
        res["path"] = {
            j: {p: {q: float((G[(p, j)] * z * masks[q]).sum()) for q in POS} for p in PATHS}
            for j in range(START + 1, NL)
        }
        # geometry / controllability
        geo = {}
        for L in range(START, NL):
            g = G[("out", L)]
            D = clean[L] - wh[L]
            Tt = Tl[L]
            s = {}
            for name, mk in [("suffix", suffix), ("mid", masks["mid"]), ("last", masks["last"])]:
                gm, Dm, Tm, rm = g * mk, D * mk, Tt * mk, z * mk
                xn = (wh[L] * mk).norm()
                s[name] = dict(
                    gnorm=float(gm.norm()), xnorm=float(xn), rel=float(gm.norm() * xn),
                    cos_g_r=cos(gm, rm), cos_g_D=cos(gm, Dm), cos_g_T=cos(gm, Tm),
                    cos_r_D=cos(rm, Dm), cos_T_D=cos(Tm, Dm),
                    nonlin=float((Dm - Tm).norm() / Dm.norm().clamp_min(1e-30)),
                    Dnorm=float(Dm.norm()), Tnorm=float(Tm.norm()), rnorm=float(rm.norm()),
                    gD=float((gm * Dm).sum()), gT=float((gm * Tm).sum()),
                )
            geo[L] = s
        res["geo"] = geo

        if finite:
            variants = [("withheld", [])]
            for L in range(17, 24):
                for p in ["mid", "last", "suffix"]:
                    for gain in (16, 64):
                        variants.append((f"out{L}:{p}:x{gain}", [("out", L, p, gain)]))
            for j in (19, 20, 21):
                for p in PATHS:
                    for gain in (16, 64):
                        variants.append((f"{p}{j}:suffix:x{gain}", [(p, j, "suffix", gain)]))
            V = len(variants)
            mk = dict(masks, suffix=suffix)
            self.reset()
            self.remove = rem.repeat(V, 1, 1)
            adds = {}
            for vi, (_, items) in enumerate(variants):
                for site, j, p, gain in items:
                    t = adds.setdefault((site, j), torch.zeros(V * 2, n, z.shape[-1], device=dev))
                    t[2 * vi : 2 * vi + 2] += gain * z * mk[p]
            self.add = adds
            with torch.no_grad():
                Cv = contrast(self.forward(I.repeat(V, 1))).tolist()
            self.reset()
            res["finite"] = {name: Cv[i] for i, (name, _) in enumerate(variants)}
        return res

    # ---------------------------------------------------------------- alpha
    def alpha(self, prompt, cues, answers=None, steps=21):
        enc = lambda s: self.t.encode(s, add_special_tokens=False)
        ids = [enc(prompt.replace("{}", w)) for w in cues]
        if len(ids[0]) != len(ids[1]):
            return None
        dif = [i for i, (a, b) in enumerate(zip(*ids)) if a != b]
        if len(dif) != 1:
            return None
        c = dif[0]
        n = len(ids[0])
        E = self.m.model.embed_tokens
        I = torch.tensor(ids, device=self.dev)
        with torch.no_grad():
            e = E(I)  # [2,T,d]
            al = torch.linspace(0, 1, steps, device=self.dev)
            emb = e[0:1].repeat(steps, 1, 1).clone()
            # alpha=0 -> cue B (index 1), alpha=1 -> cue A (index 0)
            emb[:, c] = (1 - al)[:, None] * e[1, c] + al[:, None] * e[0, c]
            self.reset()
            out = self.m.model(inputs_embeds=emb, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states  # 29 x [steps,T,d]
            logits = self.m.lm_head(out.last_hidden_state[:, -1])
        res = {"prompt": prompt, "cue": c, "n": n}
        for name, pos in [("cue", c), ("last", n - 1)]:
            share = []
            for h in hs:
                v = h[:, pos]
                d = v[-1] - v[0]
                s = ((v - v[0]) @ d) / (d @ d).clamp_min(1e-30)
                share.append(s.tolist())
            res[name] = share
        if answers is not None:
            aid = [enc(" " + a)[0] for a in answers]
            res["margin"] = (logits[:, aid[0]] - logits[:, aid[1]]).tolist()
        return res


COUNTRY_SENTENCES = [
    "My sister has always wanted to visit {} next year",
    "Last summer we flew to {} for a wedding",
    "The ambassador finally returned to {} after the talks",
    "She is writing a long book about {} and its history",
    "He grew up in {} before moving abroad",
    "The best meal I ever had was in {} during the festival",
    "They are planning to move to {} with their children",
    "Our company opened a new office in {} this spring",
]
COUNTRY_PAIRS = [
    ("France", "Japan"), ("Brazil", "Egypt"), ("Canada", "India"), ("Germany", "Mexico"),
    ("Italy", "China"), ("Spain", "Russia"), ("Kenya", "Sweden"), ("Peru", "Norway"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-finite", action="store_true")
    ap.add_argument("--skip-alpha", action="store_true")
    ap.add_argument("--out", default="boundary.json")
    a = ap.parse_args()
    t0 = time.time()
    rig = Rig(a.device)
    print("loaded", round(time.time() - t0, 1), flush=True)
    out = {"pairs": {}, "alpha": {}}
    for word, cues, answers in TASKS:
        rows = []
        for f in frames:
            for prefix in ["", "Now "]:
                if a.limit and len(rows) >= a.limit:
                    break
                rows.append(rig.pair(prefix + f.replace("light", word), cues, answers,
                                     finite=not a.no_finite))
                r = rows[-1]
                print(word, len(rows), round(r["C_clean"], 3), round(r["C_withheld"], 3),
                      "slope19", round(sum(r["slope"][19]["full"][p] for p in ("mid", "last")), 4),
                      round(time.time() - t0, 1), flush=True)
        out["pairs"][word] = rows
        with open(a.out, "w") as fh:
            json.dump(out, fh)
    if not a.skip_alpha:
        for word, cues, answers in TASKS:
            out["alpha"][word] = [
                rig.alpha(p + f.replace("light", word), cues, answers)
                for f in frames for p in ["", "Now "]
            ]
        rows = []
        for s in COUNTRY_SENTENCES:
            for A, B in COUNTRY_PAIRS:
                r = rig.alpha(s, [A, B])
                if r is not None:
                    rows.append(r)
        out["alpha"]["country"] = rows
        print("alpha done", len(rows), round(time.time() - t0, 1), flush=True)
        with open(a.out, "w") as fh:
            json.dump(out, fh)


if __name__ == "__main__":
    main()
