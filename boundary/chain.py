"""Causal test of the chain  L17H12 (context -> operand token)  ->  L20H6/H12 (operand -> last)
-> L22H15.

Per pair (clean run, both sides in one batch), with E = side-mean erasure of L17H12's output:
  TE        E at all positions                                total effect
  TE_op     E at the operand token only
  TE_rest   E everywhere except the operand token
  IE_20     clean run, L20H6+H12 outputs replaced by their values in the TE run
  DE_20     TE run, L20H6+H12 outputs held at clean values  (what is left without them)
  IE_22     clean run, L22H15 output from the TE run
  IE_both   clean run, L20H6+H12 and L22H15 from the TE run
  IE_r19    clean run, residual at the operand token after block 19 from the TE run
  DE_r19    TE run, residual at the operand token after block 19 restored to clean
  DE_r17    the same after block 17 (the L17 write itself is still erased elsewhere)
  E20       erase L20H6+H12 (all positions) in the clean run, for scale
All values are C / C_clean.
"""

import json, time, argparse
import torch
from heads import HeadRig, NH, HD
from heads2 import CTX, INTROS, ctx_prompt
from study import frames

OPERAND = {"light_use": "light", "light_is": "light", "bat": "bat", "bank": "bank",
           "hard_use": "hard", "bright_use": "bright", "cold_use": "cold"}


class ChainRig(HeadRig):
    def __init__(self, dev):
        super().__init__(dev)
        self.ops = {}   # j -> list of (kind, h, posmask, value)
        self.cap = {}
        for j, l in enumerate(self.m.model.layers):
            l.self_attn.o_proj.register_forward_pre_hook(self._ops(j))

    def _ops(self, j):
        def f(mod, args):
            x = args[0]
            B, T, _ = x.shape
            y = x.view(B, T, NH, HD)
            self.cap[j] = y.detach().clone()
            if j not in self.ops:
                return None
            y = y.clone()
            for kind, h, pm, val in self.ops[j]:
                if kind == "erase":
                    mu = y[:, :, h].mean(0, keepdim=True).expand(B, -1, -1)
                    y[:, pm, h] = mu[:, pm]
                else:
                    y[:, pm, h] = val[:, pm]
            return (y.view(B, T, -1),)
        return f

    def chain(self, prompt, cues, answers, operand):
        s = self.setup(prompt, cues, answers)
        if s is None:
            return None
        ids, c, aid = s
        n, dev = len(ids[0]), self.dev
        op_id = self.t.encode(" " + operand, add_special_tokens=False)
        if len(op_id) != 1 or op_id[0] not in ids[0][c + 1:]:
            return None
        op = max(i for i in range(c + 1, n) if ids[0][i] == op_id[0])
        I = torch.tensor(ids, device=dev)
        allp = torch.ones(n, dtype=torch.bool, device=dev)
        opm = torch.zeros(n, dtype=torch.bool, device=dev); opm[op] = True

        def run(ops=None, add=None):
            self.reset(); self.oadd = {}; self.oerase = {}
            self.ops = ops or {}
            if add:
                self.add = add
            with torch.no_grad():
                h = self.m.model(input_ids=I, use_cache=False).last_hidden_state
                lg = self.m.lm_head(h[:, -1])
            m = lg[:, aid[0]] - lg[:, aid[1]]
            caps = {j: self.cap[j] for j in range(18, 26)}
            rec = {j: self.rec[j].detach().clone() for j in (17, 19)}
            self.ops = {}
            return float((m[0] - m[1]) / 2), caps, rec

        E = lambda pm: {17: [("erase", 12, pm, None)]}
        Cc, cc, rc = run()
        TE, ct, rt = run(E(allp))
        out = dict(C_clean=Cc, op=op, n=n)
        out["TE"] = TE
        out["TE_op"] = run(E(opm))[0]
        out["TE_rest"] = run(E(~opm))[0]
        s20 = lambda src: [("set", 6, allp, src[20][:, :, 6]), ("set", 12, allp, src[20][:, :, 12])]
        s22 = lambda src: [("set", 15, allp, src[22][:, :, 15])]
        out["IE_20"] = run({20: s20(ct)})[0]
        out["DE_20"] = run({**E(allp), 20: s20(cc)})[0]
        out["IE_22"] = run({22: s22(ct)})[0]
        out["IE_both"] = run({20: s20(ct), 22: s22(ct)})[0]
        out["DE_both"] = run({**E(allp), 20: s20(cc), 22: s22(cc)})[0]

        def at_op(d):
            z = torch.zeros_like(d); z[:, op] = d[:, op]; return z
        out["IE_r19"] = run(add={("out", 19): at_op(rt[19] - rc[19])})[0]
        out["DE_r19"] = run(E(allp), add={("out", 19): at_op(rc[19] - rt[19])})[0]
        out["DE_r17"] = run(E(allp), add={("out", 17): at_op(rc[17] - rt[17])})[0]
        out["E20"] = run({20: [("erase", 6, allp, None), ("erase", 12, allp, None)]})[0]
        # where does the L17H12 write land: per position, and per downstream head
        out["pos_TE"], out["pos_IE19"] = [], []
        for i in range(n):
            pm = torch.zeros(n, dtype=torch.bool, device=dev); pm[i] = True
            out["pos_TE"].append(run(E(pm))[0])
            z = torch.zeros_like(rt[19]); z[:, i] = (rt[19] - rc[19])[:, i]
            out["pos_IE19"].append(run(add={("out", 19): z})[0])
        out["head_IE"] = {}
        for j in range(18, 26):
            for h in range(NH):
                out["head_IE"][f"{j}:{h}"] = run({j: [("set", h, allp, ct[j][:, :, h])]})[0]
        out["tokens"] = [self.t.decode([t]) for t in ids[0]]
        out["cue"] = c
        self.reset()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="chain.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    rig = ChainRig(a.device)
    jobs = {}
    for word, cues, ans in [("light", ["weight", "brightness"], ["heavy", "dark"]),
                            ("hard", ["texture", "difficulty"], ["soft", "easy"])]:
        jobs[word] = [(p + f.replace("light", word), cues, ans, word) for f in frames for p in ["", "Now "]]
    for name, tail, cues, ans in CTX:
        jobs["ctx:" + name] = [(ctx_prompt(i, tail), cues, ans, OPERAND[name]) for i in INTROS]
    res = {}
    for k, js in jobs.items():
        if a.limit:
            js = js[:a.limit]
        rows = [r for r in (rig.chain(*j) for j in js) if r]
        res[k] = rows
        print(k, len(rows), "of", len(js), round(time.time() - t0, 1), flush=True)
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
