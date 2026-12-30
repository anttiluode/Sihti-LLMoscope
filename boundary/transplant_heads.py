"""Head-level version of the December 19 pulse transplant (ComputationalContinuity).

Recipient: bare frame "Word: X\\n<cue>:". Pulse: few-minus-bare mean at the last
position after block 18 (transplant.Lab.fit_pulse, same seed and splits). For each
head h in blocks 19-21, at the last position only:
  remove : pulsed run, head h output := its bare-run output -> lost recipient log-prob
  swap   : pulsed run, head h output := own bare + (donor pulsed - donor bare)
           -> donor-minus-recipient log-prob margin shift vs the intact pulsed run
"""
import sys, json, time
import torch

sys.path.insert(0, r"D:\anttiluode\ComputationalContinuity")
import data as D  # noqa: E402
from experiment import episodes  # noqa: E402
from transplant import Lab, parse, add_last, donor_pairs  # noqa: E402

NH, HD = 16, 128
BLOCKS = [19, 20, 21]


def main():
    a = parse(["--ops", "capital", "past", "opposite"])
    lab = Lab(a)
    cap = {}   # j -> [B,NH,HD] captured last-position head outputs
    patch = {}  # j -> (h, values [B,HD])
    state = {"i": None, "t": None, "on": False}

    def hook(j):
        def f(mod, args):
            if not state["on"]:
                return None
            x = args[0]
            i, t = state["i"], state["t"]
            B, T, _ = x.shape
            cap[j] = x.view(B, T, NH, HD)[i, t].detach().clone()
            if j in patch:
                h, val = patch[j]
                y = x.clone().view(B, T, NH, HD)
                if h == "all":
                    y[i, t] = val.to(y.dtype)
                else:
                    y[i, t, h] = val.to(y.dtype)
                return (y.view(B, T, -1),)
        return f

    for j in BLOCKS:
        lab.m.layers[j].self_attn.o_proj.register_forward_pre_hook(hook(j))

    def tail(x, i, t):
        state["i"], state["t"], state["on"] = i, t, True
        z = lab.layers(x, a.source + 1, lab.n - 1)
        state["on"] = False
        return lab.net.lm_head(lab.m.norm(z)[i, t].unsqueeze(1))[:, 0].float().log_softmax(-1)

    eps = {e[0]: e[1:] for e in episodes(a.seed)}
    out = {}
    t0 = time.time()
    with torch.inference_mode():
        for op in a.ops:
            pairs, fit, test, demos = eps[op]
            delta, meta = lab.fit_pulse(op, pairs, fit, demos)
            items = [pairs[j] for j in test]
            target = [lab.enc(" " + y)[0] for _, y, _ in items]
            donors, _ = donor_pairs(target, a.seed + 157)
            texts = [D.zero(x, D.CUES[op]) for x, _, _ in items]
            x, i, t = lab.begin(texts)
            xp = add_last(x, i, t, delta)
            ix = torch.arange(len(items), device=lab.device)
            r = torch.tensor(target, device=lab.device)
            d = r[donors]
            patch.clear()
            lp_bare = tail(x, i, t); bare = {j: cap[j].clone() for j in BLOCKS}
            lp_pul = tail(xp, i, t); pul = {j: cap[j].clone() for j in BLOCKS}
            rec = lambda lp: lp[ix, r]
            marg = lambda lp: lp[ix, d] - lp[ix, r]
            base_rec, base_marg = rec(lp_pul), marg(lp_pul)
            lift = (rec(lp_pul) - rec(lp_bare)).mean().item()
            hit_pul = (lp_pul.argmax(1) == r).float().mean().item()
            hit_bare = (lp_bare.argmax(1) == r).float().mean().item()
            res = dict(n=len(items), lift=lift, hit_pulsed=hit_pul, hit_bare=hit_bare,
                       remove={}, swap={}, diffnorm={})
            for j in BLOCKS:
                dif = pul[j] - bare[j]  # [B,NH,HD]
                res["diffnorm"][j] = dif.float().norm(dim=-1).mean(0).tolist()
                for h in list(range(NH)) + ["all"]:
                    if h == "all":
                        patch[j] = ("all", bare[j])
                    else:
                        patch[j] = (h, bare[j][:, h])
                    lp = tail(xp, i, t)
                    res["remove"][f"{j}:{h}"] = (base_rec - rec(lp)).mean().item() / max(lift, 1e-9)
                    if h == "all":
                        patch[j] = ("all", bare[j] + dif[donors])
                    else:
                        patch[j] = (h, bare[j][:, h] + dif[donors][:, h])
                    lp = tail(xp, i, t)
                    res["swap"][f"{j}:{h}"] = dict(
                        shift=(marg(lp) - base_marg).mean().item(),
                        donor_top=(lp.argmax(1) == d).float().mean().item())
                    patch.pop(j)
            out[op] = res
            print(op, len(items), "lift", round(lift, 3), "hit", hit_bare, "->", hit_pul,
                  round(time.time() - t0, 1), flush=True)
    with open("transplant_heads.json", "w") as fh:
        json.dump(out, fh)
    for op, res in out.items():
        print(f"\n===== {op}: n={res['n']}, lift {res['lift']:.2f} nats, hit bare {res['hit_bare']:.2f} pulsed {res['hit_pulsed']:.2f}")
        for j in BLOCKS:
            rm = [res["remove"][f"{j}:{h}"] for h in range(NH)]
            sw = [res["swap"][f"{j}:{h}"]["shift"] for h in range(NH)]
            print(f"B{j} remove all {100*res['remove'][f'{j}:all']:6.1f}%  swap all shift {res['swap'][f'{j}:all']['shift']:6.2f} donor_top {res['swap'][f'{j}:all']['donor_top']:.2f}")
            print("   remove% " + " ".join(f"{100*v:5.1f}" for v in rm))
            print("   swapD   " + " ".join(f"{v:5.2f}" for v in sw))


if __name__ == "__main__":
    main()
