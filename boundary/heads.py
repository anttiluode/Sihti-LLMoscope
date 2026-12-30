"""Head-level view of the block 19-21 boundary.

1. V-read attribution (withheld run, linear, exact at first order):
   for query head h in block j, the value path carries
       dO_h[t] = sum_s alpha_h[t,s] * dV_kv(h)[s],   dV = d/de v_proj(rms(x + e*r_src))
   and its effect on C is grad(C wrt o_proj input)_h . dO_h.  Summed over heads this
   equals the v-path slope in boundary.json.
2. Head erasure (clean run, finite): replace head h's output at block j by its
   side-mean (the Sihti erasure applied to one head's write), at all positions or
   at the last position only, and measure the drop in C.
"""

import json, sys, time, argparse
import torch
from torch.func import jvp
from boundary import Rig, TASKS, frames, rms

NH, HD, NKV = 16, 128, 8
VBLOCKS = range(14, 24)
EBLOCKS = range(10, 26)

CAP_FRAMES = [
    "The capital of {} is",
    "Q: What is the capital city of {}?\nA:",
    "In {}, the capital city is",
    "Name the capital of {}. Answer:",
    "The seat of government of {} is in",
    "Everyone knows that the capital of {} is",
    "If you fly to the capital of {}, you land in",
    "Travel guide: the capital of {} is the city of",
]
CAP_PAIRS = [
    ("Germany", "China", "Berlin", "Beijing"), ("France", "Japan", "Paris", "Tokyo"),
    ("Italy", "Spain", "Rome", "Madrid"), ("Russia", "Egypt", "Moscow", "Cairo"),
    ("Poland", "Greece", "Warsaw", "Athens"), ("Kenya", "Peru", "Nairobi", "Lima"),
    ("Canada", "Cuba", "Ottawa", "Havana"), ("Norway", "Austria", "Oslo", "Vienna"),
]


class HeadRig(Rig):
    def __init__(self, dev):
        super().__init__(dev)
        self.oadd = {}      # j -> additive tensor on o_proj input
        self.oerase = {}    # j -> list of (variant, head, posmask)
        self.attn = {}
        for j, l in enumerate(self.m.model.layers):
            l.self_attn.o_proj.register_forward_pre_hook(self._o(j))
            l.self_attn.register_forward_hook(self._a(j))

    def _o(self, j):
        def f(mod, args):
            x = args[0]
            if j in self.oerase:
                B, T, _ = x.shape
                y = x.clone().view(B // 2, 2, T, NH, HD)
                for v, h, pm in self.oerase[j]:
                    mu = y[v, :, :, h].mean(0, keepdim=True)
                    y[v, :, pm, h] = mu.expand(2, -1, -1)[:, pm]
                x = y.view(B, T, -1)
            if j in self.oadd:
                x = x + self.oadd[j]
            return (x,)
        return f

    def _a(self, j):
        def f(mod, args, out):
            if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                self.attn[j] = out[1].detach()
        return f

    def setup(self, prompt, cues, answers):
        enc = lambda s: self.t.encode(s, add_special_tokens=False)
        ids = [enc(prompt.replace("{}", w)) for w in cues]
        if len(ids[0]) != len(ids[1]):
            return None
        dif = [i for i, (a, b) in enumerate(zip(*ids)) if a != b]
        aid = [enc(" " + a) for a in answers]
        if len(dif) != 1 or any(len(a) != 1 for a in aid):
            return None
        return ids, dif[0], [a[0] for a in aid]

    def heads(self, prompt, cues, answers):
        s = self.setup(prompt, cues, answers)
        if s is None:
            return None
        ids, c, aid = s
        n, dev = len(ids[0]), self.dev
        I = torch.tensor(ids, device=dev)
        mk = {k: torch.zeros(n, 1, device=dev) for k in ["cue", "mid", "last"]}
        mk["cue"][c] = 1
        mk["mid"][c + 1:n - 1] = 1
        mk["last"][n - 1] = 1
        suffix = mk["mid"] + mk["last"]

        def contrast(logits):
            m = (logits[:, aid[0]] - logits[:, aid[1]]).view(-1, 2)
            return (m[:, 0] - m[:, 1]) / 2

        def run(ids_):
            h = self.m.model(input_ids=ids_, use_cache=False, output_attentions=True).last_hidden_state
            return self.m.lm_head(h[:, -1])

        # clean
        self.reset(); self.oadd = {}; self.oerase = {}
        with torch.no_grad():
            Cc = float(contrast(run(I))[0])
        z = self.rec[5].detach() - self.rec[5].detach().mean(0, keepdim=True)
        rem = z * suffix

        # withheld gradient pass with o_proj probes
        self.reset(); self.remove = rem
        probes = {j: torch.zeros(2, n, NH * HD, device=dev, requires_grad=True) for j in VBLOCKS}
        self.oadd = probes
        with torch.enable_grad():
            Cw_t = contrast(run(I))[0]
            gr = torch.autograd.grad(Cw_t, [probes[j] for j in VBLOCKS])
        go = dict(zip(VBLOCKS, gr))
        Cw = float(Cw_t)
        xin = {j: self.cur[("x", j)].detach() for j in VBLOCKS}
        att = {j: self.attn[j] for j in VBLOCKS}  # [2,H,T,T]
        self.oadd = {}
        vread = {}
        for j in VBLOCKS:
            l = self.m.model.layers[j]
            f = lambda d: l.self_attn.v_proj(rms(xin[j] + d, l.input_layernorm))
            row = {}
            for src in ["cue", "mid"]:
                _, dV = jvp(f, (torch.zeros_like(z),), (z * mk[src],))
                dV = dV.view(2, n, NKV, HD).repeat_interleave(NH // NKV, dim=2)  # [2,T,H,HD]
                dO = torch.einsum("bhts,bshd->bthd", att[j], dV)
                g = go[j].view(2, n, NH, HD)
                e = (g * dO).sum(-1)  # [2,T,H]
                row[src] = {"all": e.sum((0, 1)).tolist(), "last": e[:, -1].sum(0).tolist()}
            # attention mass from last token onto cue / mid, per head (mean over sides)
            a = att[j][:, :, -1]  # [2,H,T]
            row["mass_cue"] = a[:, :, c].mean(0).tolist()
            row["mass_mid"] = (a * mk["mid"][:, 0]).sum(-1).mean(0).tolist()
            vread[j] = row

        # head erasure in the clean run
        variants = [(j, h, d) for j in EBLOCKS for h in range(NH) for d in ("all", "last")]
        out = {}
        chunk = 128
        for k in range(0, len(variants), chunk):
            vs = variants[k:k + chunk]
            self.reset(); self.oadd = {}
            self.oerase = {}
            for vi, (j, h, d) in enumerate(vs):
                pm = torch.ones(n, dtype=torch.bool, device=dev) if d == "all" else mk["last"][:, 0].bool()
                self.oerase.setdefault(j, []).append((vi, h, pm))
            with torch.no_grad():
                Cv = contrast(run(I.repeat(len(vs), 1))).tolist()
            for (j, h, d), cv in zip(vs, Cv):
                out[f"{j}:{h}:{d}"] = cv
        self.oerase = {}
        self.reset()
        return dict(prompt=prompt, cues=cues, answers=answers, C_clean=Cc, C_withheld=Cw,
                    vread=vread, erase=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="heads.json")
    a = ap.parse_args()
    t0 = time.time()
    rig = HeadRig(a.device)
    res = {}
    for word, cues, answers in TASKS:
        rows = []
        for f in frames:
            for p in ["", "Now "]:
                rows.append(rig.heads(p + f.replace("light", word), cues, answers))
        res[word] = rows
        print(word, len(rows), round(time.time() - t0, 1), flush=True)
    rows = []
    for f in CAP_FRAMES:
        for A, B, ca, cb in CAP_PAIRS:
            r = rig.heads(f, [A, B], [ca, cb])
            if r is not None:
                rows.append(r)
    res["capital"] = rows
    print("capital", len(rows), round(time.time() - t0, 1), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
