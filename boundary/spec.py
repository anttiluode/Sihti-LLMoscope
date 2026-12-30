"""spec.py: declarative interventions on Qwen3-1.7B pair prompts (agreed with Astra, hi.txt).

    task light, ctx:bat          # task sets; several allowed; ctx:* expands
    limit 4                      # pairs per task (0 = all)
    report C, top1, kl           # columns printed (all metrics are always logged)
    TE    = clean | erase(L17.H12)
    IE_20 = clean | take(L20.H6, L20.H12, from=TE)
    DE_20 = TE    | take(L20.H6, L20.H12, from=clean)
    W     = clean | erase(resid[5], at=suffix)        # = Sihti withheld branch
    H{j}.{h} = clean | take(L{j}.H{h}, from=TE) for j in 18..25, h in 0..15

TARGETS (block j)
  Lj.Hh    head h slice of the o_proj input (16 heads)       Lj.H*  all of them
  Lj.Qh    query head h after q_norm, before RoPE (16)       Lj.Q*
  Lj.Kg    key group g after k_norm, before RoPE (8)         Lj.K*
  Lj.Vg    value group g, v_proj output (8)                  Lj.V*
  Lj.q Lj.k Lj.v   inputs of q_proj / k_proj / v_proj (path sites: they do NOT isolate heads)
  Lj.mlp   MLP module input          Lj.attn  o_proj output        resid[j]  output of block j
  GQA: query head h reads K/V group h // 2.
OPS
  erase(T.., at=P)           paired mean (mean over the pair's two sides)
  erase0(T.., at=P)          zero
  eraseD(T.., at=P)          dataset mean over the task's pair set (both sides), aligned from
                             the last token; dataset id = task@pairset
  take(T.., from=R, at=P)    value of the same site in run R (interchange)
  take(T.., from=R, k=a)     difference push: own value + a (R's value - own value); a=1 is take, a=0 is identity
  take(resid[j], from=R, drop=w1/w2/..)   take minus the difference's component along those words' J-lens
                             directions u_w J_{j+1} (orthonormalized); drop=rand<N> = N random directions
  take(T.., from=R@style)    ... in run R on the aligned pair of the sibling task <w>@style:<k>
                             (R@style:k picks another mentioned word too, e.g. clean@pnote:a0)
  take(T.., from=R1@s1, base=R2@s2)   own value + (R1 - R2): carry a difference into this context
                             (cross-condition interchange; R must be take-free, pairs must align)
  scale(T.., k, at=P)
  copy(Lj.Xa, to=Lj.Xb, at=P)  within the run, slice b := slice a (same site and block); with shared
                             K/V, copy(L22.H15, to=L22.H14) gives H14 H15's attention, keeping H14's W_O
POS  all (default) last cue op mid suffix a0 a1 (earlier copies of an answer token; a0-1 = token before)
     tok:<word> (every shared occurrence of that token) <int> (negative = from end); join with +; ~P complement
Ops apply in the order written; within a block the order is q/k/v inputs, Q/K/V slices, heads,
attn, mlp, resid.

METRICS per pair: C = half side contrast of logit(a0)-logit(a1) at the last token; m0, m1 =
the two signed side margins; ent = side-mean entropy at last (nats); pab = side-mean p(a0)+p(a1);
top1 = share of sides whose full-vocabulary argmax is that side's
answer; kl = mean over sides of KL(clean || run) at the last token.
Aggregates: rel = mean_i(C_i / clean_i) over pairs with |clean_i| >= EPS (n_valid reported,
pairs never dropped), ratio_of_means = mean(C) / mean(clean), plus means of the rest.

CHECKS per pair (status "ok" only if all < TOL): batch invariance (a clean copy rides in every
batch), identity take, and two linearity identities: erase(L14.v) == erase(L14.V*) and
erase(L14.attn) == erase(L14.H*).

LEDGER map.jsonl, single writer (lock file), append-only. Record id = hash(spec, task, run,
pairset, engine, rev, limit). Fields: id, t, task, run, def, spec (sha; text in specs/<sha>.spec),
engine (sha of this file) + git HEAD, pairset, rev, n, n_valid, metrics, checks, status,
supersedes. A correction is a new record whose header names `supersedes <id>`.

CLI:    py -3.13 spec.py run x.spec [--limit N] [--out x.json] [--nolog]
Server: py -3.13 spec.py serve [--port 8766]   POST the spec text to /run;
        GET / = causal graph page (graph.html), /map = graph data (graph.py), /tasks
"""

import re, os, sys, json, time, math, itertools, argparse, hashlib, subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from boundary import MODEL, REV  # noqa: E402

NH, NKV, HD, NL = 16, 8, 128, 28
MAXV = 64
EPS = 0.1
TOL = 1e-3
MAP = os.path.join(HERE, "map.jsonl")
SPECS = os.path.join(HERE, "specs")
SITE_ORDER = ["q", "k", "v", "Q", "K", "V", "head", "attn", "mlp", "resid"]
NHEADS = {"Q": NH, "K": NKV, "V": NKV, "head": NH}
sha = lambda b: hashlib.sha1(b if isinstance(b, bytes) else b.encode()).hexdigest()


# ------------------------------------------------------------------ tasks
def task_sets():
    from study import frames
    from heads import CAP_FRAMES, CAP_PAIRS
    from heads2 import CTX, INTROS, ctx_prompt, OPP_FRAMES, OPP_PAIRS, SYN_FRAMES, SYN_PAIRS
    from chain import OPERAND
    T = {}
    for w, cues, ans in [("light", ["weight", "brightness"], ["heavy", "dark"]),
                         ("hard", ["texture", "difficulty"], ["soft", "easy"])]:
        T[w] = [(p + f.replace("light", w), cues, ans, w) for f in frames for p in ["", "Now "]]
    for name, tail, cues, ans in CTX:
        T["ctx:" + name] = [(ctx_prompt(i, tail), cues, ans, OPERAND[name]) for i in INTROS]
    T["opp"] = [(f, [A, B], [a, b], None) for f in OPP_FRAMES for A, B, a, b in OPP_PAIRS]
    T["syn"] = [(f, [A, B], [a, b], None) for f in SYN_FRAMES for A, B, a, b in SYN_PAIRS]
    T["capital"] = [(f, [A, B], [a, b], None) for f in CAP_FRAMES for A, B, a, b in CAP_PAIRS]
    # answer-token repetition in a neutral prefix (copy-suppression test); cue and frame unchanged
    for w, cues, (a0, a1) in [("light", ["weight", "brightness"], ["heavy", "dark"]),
                              ("hard", ["texture", "difficulty"], ["soft", "easy"]),
                              # more ambiguous words, same frames, for word-transfer tests (added 2026-12-30)
                              ("old", ["age", "novelty"], ["young", "new"]),
                              ("hot", ["temperature", "taste"], ["cold", "mild"]),
                              ("right", ["direction", "correctness"], ["left", "wrong"]),
                              ("rich", ["wealth", "flavor"], ["poor", "bland"])]:
        pre = {"none": "", "a0": f"Note the word {a0}. ", "a1": f"Note the word {a1}. ",
               "both": f"Note the words {a0} and {a1}. ", "ctl": "Note the word table. "}
        for k, p in pre.items():
            T[f"{w}@{k}"] = [(p + q + f.replace("light", w), cues, [a0, a1], w) for f in frames for q in ["", "Now "]]
        # prefix syntax / distance variants: <w>@<style>:<a0|a1>
        styles = {"word": "Note the word {}. ", "the": "Note the {}. ", "bare": "Note {}. ", "colon": "Note: {}. ",
                  "term": "Note the term {}. ", "box": "Note the box {}. ",
                  "far": "Note the word that comes next: {}. ", "ignore": "Ignore the word {}. ",
                  "pnote": "Please note the word {}. ", "pignore": "Please ignore the word {}. ",
                  # aligned with pnote/pignore token for token (7 tokens, mention at 4): synonym and indirect pairs
                  "pkeep": "Please keep the word {}. ", "pdrop": "Please drop the word {}. ",
                  "hint": "Hint: the word {}. ", "noise": "Noise: the word {}. "}
        for st, p in styles.items():
            for k, a in (("a0", a0), ("a1", a1)):
                T[f"{w}@{st}:{k}"] = [(p.format(a) + q + f.replace("light", w), cues, [a0, a1], w)
                                      for f in frames for q in ["", "Now "]]
    return T


def expand_tasks(names, T):
    out = []
    for n in names:
        if n.endswith("*"):
            out += [k for k in T if k.startswith(n[:-1])]
        elif n in T:
            out.append(n)
        else:
            raise ValueError(f"unknown task {n!r}; known: {', '.join(T)}")
    return out


# ------------------------------------------------------------------ parser
TGT = re.compile(r"^L(\d+)\.(H|Q|K|V)(\d+|\*)$|^L(\d+)\.(q|k|v|mlp|attn)$|^resid\[(\d+)\]$")
OPS = ("erase", "erase0", "eraseD", "take", "scale", "copy")


def _targets(tok):
    m = TGT.match(tok)
    if not m:
        return None
    if m.group(6) is not None:
        return [("resid", int(m.group(6)), None)]
    if m.group(4) is not None:
        return [(m.group(5), int(m.group(4)), None)]
    j, kind = int(m.group(1)), m.group(2)
    site = "head" if kind == "H" else kind
    n = NHEADS[site]
    if m.group(3) == "*":
        return [(site, j, h) for h in range(n)]
    h = int(m.group(3))
    if h >= n:
        raise ValueError(f"{tok}: index {h} out of range (0..{n - 1})")
    return [(site, j, h)]


def _split(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def parse_op(txt):
    m = re.match(r"^(\w+)\((.*)\)$", txt.strip())
    if not m or m.group(1) not in OPS:
        raise ValueError(f"bad op: {txt} (ops: {', '.join(OPS)})")
    kind, args = m.group(1), _split(m.group(2))
    op = {"kind": kind, "tgts": [], "at": "all", "src": None, "k": None, "to": None, "drop": None, "base": None}
    for a in args:
        if "=" in a:
            key, val = [x.strip() for x in a.split("=", 1)]
            if key == "from":
                op["src"] = val
            elif key == "at":
                op["at"] = val
            elif key == "k":
                op["k"] = float(val)
            elif key == "base":  # take adds (from - base) to the own value: a difference carried across contexts
                if "@" not in val:
                    raise ValueError(f"base= needs a sibling run R@style in {txt}")
                op["base"] = val
            elif key == "drop":  # words a/b/c, or rand<N>: remove their J-lens directions from the taken difference
                op["drop"] = val
            elif key == "to":
                op["to"] = _targets(val)
                if not op["to"] or len(op["to"]) != 1:
                    raise ValueError(f"to= needs one slice target in {txt}")
            else:
                raise ValueError(f"bad kwarg {key} in {txt}")
        else:
            t = _targets(a)
            if t is not None:
                op["tgts"] += t
            elif kind == "scale" and op["k"] is None:
                op["k"] = float(a)
            else:
                raise ValueError(f"bad argument {a!r} in {txt}")
    if not op["tgts"]:
        raise ValueError(f"no targets in {txt}")
    if kind == "take" and not op["src"]:
        raise ValueError(f"take needs from= in {txt}")
    if kind == "scale" and op["k"] is None:
        raise ValueError(f"scale needs k in {txt}")
    if kind == "copy":
        if not op["to"] or len(op["tgts"]) != 1:
            raise ValueError(f"copy needs one source and to= in {txt}")
        (s1, j1, h1), (s2, j2, h2) = op["tgts"][0], op["to"][0]
        if (s1, j1) != (s2, j2) or h1 is None:
            raise ValueError(f"copy works between slices of one site and block: {txt}")
        op["tgts"] = [(s2, j2, h2)]
        op["k"] = h1  # source slice index
    return op


def _rng(s):
    a, b = [int(x) for x in s.split("..")]
    return range(a, b + 1) if a <= b else range(a, b - 1, -1)


def parse(text):
    hdr = {"task": [], "limit": 0, "report": ["C"], "supersedes": None}
    runs = {"clean": {"ops": [], "line": "clean"}}
    order = []
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("task "):
            hdr["task"] += [t.strip() for t in line[5:].split(",") if t.strip()]; continue
        if line.startswith("limit "):
            hdr["limit"] = int(line[6:]); continue
        if line.startswith("report "):
            hdr["report"] = [t.strip() for t in line[7:].split(",") if t.strip()]; continue
        if line.startswith("supersedes "):
            hdr["supersedes"] = line[11:].strip(); continue
        lines = [line]
        m = re.match(r"^(.*?)\s+for\s+(\w+\s+in\s+-?\d+\.\.-?\d+(?:\s*,\s*\w+\s+in\s+-?\d+\.\.-?\d+)*)$", line)
        if m:
            body, loops = m.group(1), re.findall(r"(\w+)\s+in\s+(-?\d+\.\.-?\d+)", m.group(2))
            lines = []
            for combo in itertools.product(*[_rng(r) for _, r in loops]):
                b = body
                for (v, _), x in zip(loops, combo):
                    b = b.replace("{" + v + "}", str(x))
                lines.append(b)
        for ln in lines:
            name, rhs = [x.strip() for x in ln.split("=", 1)]
            if name in runs:
                raise ValueError(f"run {name!r} defined twice")
            parts = [p.strip() for p in rhs.split("|")]
            base = parts[0]
            if base not in runs:
                raise ValueError(f"{name}: unknown base run {base!r}")
            ops = list(runs[base]["ops"]) + [parse_op(p) for p in parts[1:]]
            for o in ops:
                if o.get("base") and o["base"].split("@")[0] not in runs:
                    raise ValueError(f"unknown base run {o['base']}")
                if o["src"] and o["src"].split("@")[0] not in runs:
                    raise ValueError(f"{name}: take from unknown run {o['src']!r} (define it above)")
            runs[name] = {"ops": ops, "line": ln}
            order.append(name)
    return hdr, runs, order


CHECK_RUNS = {
    "__id": "take(resid[14], L14.H*, L14.v, from=clean)",
    "__lin_v_a": "erase(L14.v)", "__lin_v_b": "erase(L14.V*)",
    "__lin_o_a": "erase(L14.attn)", "__lin_o_b": "erase(L14.H*)",
}


# ------------------------------------------------------------------ engine
class Engine:
    def __init__(self, device="cuda:0", attn="eager"):
        opts = dict(local_files_only=True, revision=REV)
        self.dev = device
        self.t = AutoTokenizer.from_pretrained(MODEL, **opts)
        self.m = AutoModelForCausalLM.from_pretrained(
            MODEL, **opts, dtype=torch.float32, device_map={"": device},
            attn_implementation=attn, use_kernels=False).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.ops, self.capv, self.cap = {}, [], {}
        for j, l in enumerate(self.m.model.layers):
            a = l.self_attn
            for s, mod in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("head", a.o_proj), ("mlp", l.mlp)):
                mod.register_forward_pre_hook(self._pre(s, j))
            for s, mod in (("Q", a.q_norm), ("K", a.k_norm), ("V", a.v_proj), ("attn", a.o_proj), ("resid", l)):
                mod.register_forward_hook(self._post(s, j))
        self.T = task_sets()
        self.probe_heads, self.probe_out = {}, {}
        from transformers.models.qwen3 import modeling_qwen3 as mq
        orig = mq.eager_attention_forward

        def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
            hs = self.probe_heads.get(module.layer_idx)
            if hs:
                k = mq.repeat_kv(key, module.num_key_value_groups)
                sc = torch.matmul(query[:, :, -1:], k.transpose(2, 3))[:, :, 0] * scaling  # [B, H, T] last query row
                self.probe_out[module.layer_idx] = sc[:, hs].detach()
            return orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
        mq.eager_attention_forward = eager
        self.engine = sha(open(__file__, "rb").read())[:12]
        try:
            self.git = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip()
        except OSError:
            self.git = None

    # hooks -------------------------------------------------------------
    def _view(self, site, x):
        B, T = x.shape[0], x.shape[1]
        if site in NHEADS:
            return x.reshape(B // 2, 2, T, NHEADS[site], HD)
        return x.reshape(B // 2, 2, T, x.shape[-1])

    def _apply(self, site, j, x):
        lst = self.ops.get((site, j))
        if not lst and not self.capv:
            return None
        y = self._view(site, x)
        if lst:
            y = y.clone()
            for v, o in lst:
                pm, h = o["pm"], o["h"]
                idx = (v, slice(None), pm) + ((h,) if h is not None else ())
                k = o["kind"]
                if k == "erase":
                    cur = y[idx]
                    y[idx] = cur.mean(0, keepdim=True).expand_as(cur)
                elif k == "erase0":
                    y[idx] = 0
                elif k == "take" and o.get("bval") is not None:  # cur + k (from - base), optionally minus span(B)
                    cur = y[idx]
                    diff = o["val"][:, pm] - o["bval"][:, pm]
                    if o.get("B") is not None:
                        B = o["B"].to(diff.dtype)
                        diff = diff - (diff @ B) @ B.T
                    y[idx] = cur + (o["k"] if o["k"] is not None else 1.0) * diff
                elif k == "take" and o.get("B") is not None:  # take minus the difference's component in span(B)
                    cur = y[idx]
                    diff = o["val"][:, pm] - cur
                    B = o["B"].to(diff.dtype)
                    y[idx] = cur + (o["k"] if o["k"] is not None else 1.0) * (diff - (diff @ B) @ B.T)
                elif k == "take" and o["k"] is not None:  # difference scaling: cur + k (src - cur)
                    cur = y[idx]
                    y[idx] = cur + o["k"] * (o["val"][:, pm] - cur)
                elif k in ("take", "eraseD"):
                    y[idx] = o["val"][:, pm]
                elif k == "copy":
                    y[idx] = y[(v, slice(None), pm, o["k"])]
                else:
                    y[idx] = y[idx] * o["k"]
        if self.capv:
            self.cap[(site, j)] = y[self.capv].detach().clone()
        return y.reshape(x.shape) if lst else None

    def _pre(self, site, j):
        def f(mod, args):
            y = self._apply(site, j, args[0])
            return None if y is None else (y,) + tuple(args[1:])
        return f

    def _post(self, site, j):
        def f(mod, args, out):
            tup = isinstance(out, tuple)
            x = out[0] if tup else out
            y = self._apply(site, j, x)
            if y is None:
                return None
            return (y,) + tuple(out[1:]) if tup else y
        return f

    # pairs -------------------------------------------------------------
    def setup(self, prompt, cues, answers, operand):
        enc = lambda s: self.t.encode(s, add_special_tokens=False)
        ids = [enc(prompt.replace("{}", w)) for w in cues]
        if len(ids[0]) != len(ids[1]):
            return None
        dif = [i for i, (a, b) in enumerate(zip(*ids)) if a != b]
        aid = [enc(" " + a) for a in answers]
        if len(dif) != 1 or any(len(a) != 1 for a in aid):
            return None
        c, n = dif[0], len(ids[0])
        op = None
        if operand:
            oid = enc(" " + operand)
            hits = [i for i in range(c + 1, n) if len(oid) == 1 and ids[0][i] == oid[0]]
            op = hits[-1] if hits else None
        return dict(ids=ids, cue=c, n=n, aid=[a[0] for a in aid], op=op, prompt=prompt, cues=cues, answers=answers)

    def posmask(self, at, P):
        if at.startswith("~"):
            return ~self.posmask(at[1:], P)
        n = P["n"]
        pm = torch.zeros(n, dtype=torch.bool, device=self.dev)
        for part in at.split("+"):
            part = part.strip()
            if part == "all":
                pm[:] = True
            elif part == "last":
                pm[n - 1] = True
            elif part == "cue":
                pm[P["cue"]] = True
            elif part == "op":
                if P["op"] is None:
                    raise ValueError(f"no operand in: {P['prompt']}")
                pm[P["op"]] = True
            elif part == "mid":
                pm[P["cue"] + 1:n - 1] = True
            elif part == "suffix":
                pm[P["cue"] + 1:] = True
            elif re.match(r"^a[01]([+-]\d+)?$", part):  # earlier copies of an answer token, optional offset
                tok, off = P["aid"][int(part[1])], int(part[2:] or 0)
                for i in range(n - 1):
                    if P["ids"][0][i] == tok and P["ids"][1][i] == tok and 0 <= i + off < n:
                        pm[i + off] = True
            elif part.startswith("tok:"):  # every shared occurrence of a single token, e.g. tok:word
                tid = self.t.encode(" " + part[4:], add_special_tokens=False)
                if len(tid) == 1:
                    for i in range(n):
                        if P["ids"][0][i] == tid[0] and P["ids"][1][i] == tid[0]:
                            pm[i] = True
            else:
                pm[int(part)] = True
        return pm

    def _forward(self, I, k):
        with torch.no_grad():
            h = self.m.model(input_ids=I.repeat(k, 1), use_cache=False).last_hidden_state
            return self.m.lm_head(h[:, -1]).float()

    # dataset means for eraseD ------------------------------------------
    def dataset_means(self, pairs, sites):
        acc = {}
        for P in pairs:
            I = torch.tensor(P["ids"], device=self.dev)
            self.ops, self.capv, self.cap = {}, [0], {}
            self._forward(I, 1)
            for s in sites:
                x = self.cap[s][0]                       # [2, T, ...]
                x = x.flip(1).sum(0)                     # aligned from the last token
                if s not in acc:
                    acc[s] = [torch.zeros((64,) + x.shape[1:], device=self.dev), torch.zeros(64, device=self.dev)]
                T = x.shape[0]
                acc[s][0][:T] += x
                acc[s][1][:T] += 2
            self.cap = {}
        self.capv = []
        return {s: a / c.clamp(min=1).view(-1, *([1] * (a.dim() - 1))) for s, (a, c) in acc.items()}

    # one pair, all runs ------------------------------------------------
    def sibling(self, task, style):
        """light@ignore:a0 + 'word' -> light@word:a0"""
        if not re.match(r"^[^@]+@[^:]+:[^:]+$", task):
            raise ValueError(f"from=R@{style} needs a <w>@<style>:<k> task, got {task}")
        if style.startswith("/"):  # explicit task in another family: '/old/pnote:a0' -> old@pnote:a0 (phrase positions only)
            return style[1:].replace("/", "@", 1)
        if ":" in style:  # full sibling: light@pignore:a1 + 'pnote:a0' -> light@pnote:a0 (another mentioned word)
            return re.sub(r"@.*$", f"@{style}", task)
        return re.sub(r"@[^:]+:", f"@{style}:", task)

    def ext_caps(self, P2, ops):
        """captures of a take-free run on a sibling pair"""
        I = torch.tensor(P2["ids"], device=self.dev)
        self.ops, self.capv, self.cap = {}, [0], {}
        for o in ops:
            if o["src"]:
                raise ValueError("an external source run may not itself take()")
            pm = self.posmask(o["at"], P2)
            for site, j, h in o["tgts"]:
                self.ops.setdefault((site, j), []).append((0, dict(kind=o["kind"], pm=pm, h=h, k=o["k"])))
        self._forward(I, 1)
        c = {key: t[0] for key, t in self.cap.items()}
        self.ops, self.capv, self.cap = {}, [], {}
        return c

    def drop_basis(self, spec_, j):
        """Orthonormal basis (d, r) of J-lens vectors v_t = u_t J_l for resid[j] (= hidden_states[j+1]),
        or of r random directions for rand<r> (seed 0)."""
        key = (spec_, j)
        self._bases = getattr(self, "_bases", {})
        if key not in self._bases:
            d = self.m.config.hidden_size
            if spec_.startswith("rand"):
                g = torch.Generator().manual_seed(0)
                V = torch.randn(d, int(spec_[4:]), generator=g).to(self.dev)
            else:
                if not hasattr(self, "J"):
                    self.J = torch.load(JLENS, map_location=self.dev, weights_only=False)
                ids = []
                for w in spec_.split("/"):
                    t = self.t.encode(" " + w, add_special_tokens=False)
                    if len(t) != 1:
                        raise ValueError(f"drop word {w!r} is {len(t)} tokens")
                    ids.append(t[0])
                U = self.m.lm_head.weight[ids].float()                 # (r, d)
                V = (U @ self.J[j + 1].float()).T                    # (d, r): v_t = u_t J_l
            Q, _ = torch.linalg.qr(V.float())
            self._bases[key] = Q
        return self._bases[key]

    def run_pair(self, P, runs, order, dmeans, ext=None):
        I = torch.tensor(P["ids"], device=self.dev)
        allruns = {"clean": []}
        allruns.update({k: runs[k]["ops"] for k in order})
        allruns.update({k: [parse_op(v)] for k, v in CHECK_RUNS.items()})
        need = {o["src"] for ops in allruns.values() for o in ops if o["src"]}
        done, caps, out = set(), {}, {}
        for key, P2 in (ext or {}).items():  # key = "R@style"
            cross = key.split("@")[1].startswith("/")
            if cross:  # another family: only positions inside the shared 6-token instruction phrase may be taken
                for ops in allruns.values():
                    for o in ops:
                        if key in (o["src"], o.get("base")):
                            idx = self.posmask(o["at"], P).nonzero()
                            if len(idx) == 0 or idx.max().item() > 5 or min(P["n"], P2["n"]) < 6:
                                raise ValueError(f"{key}: cross-family takes need at= within positions 0..5")
            elif P2["n"] != P["n"] or P2["cue"] != P["cue"]:
                raise ValueError(f"{key}: sibling pair not aligned with {P['prompt']!r}")
            caps[key] = self.ext_caps(P2, runs[key.split("@")[0]]["ops"])
            if cross:  # crop/pad the position axis to this pair's length (only positions 0..5 are ever read)
                for sk, t in caps[key].items():
                    u = t.new_zeros((t.shape[0], P["n"]) + tuple(t.shape[2:]))
                    m = min(P["n"], t.shape[1])
                    u[:, :m] = t[:, :m]
                    caps[key][sk] = u
            done.add(key)
        lp_clean, clean_dev = None, 0.0
        a0, a1 = P["aid"]
        pending = list(allruns)
        while pending:
            wave = [k for k in pending if all(o["src"] in done for o in allruns[k] if o["src"])]
            if not wave:
                raise ValueError(f"circular take dependencies among {pending}")
            for s in range(0, len(wave), MAXV):
                chunk = wave[s:s + MAXV]
                batch = chunk + (["__clean_copy"] if "clean" in done else [])
                self.ops, self.capv, self.cap = {}, [i for i, k in enumerate(batch) if k in need], {}
                for v, k in enumerate(batch):
                    for o in allruns.get(k, []):
                        pm = self.posmask(o["at"], P)
                        for site, j, h in o["tgts"]:
                            e = dict(kind=o["kind"], pm=pm, h=h, k=o["k"])
                            if o.get("drop"):
                                if site != "resid" or o["kind"] != "take":
                                    raise ValueError("drop= works only with take on resid[j]")
                                e["B"] = self.drop_basis(o["drop"], j)
                            if o["kind"] == "take":
                                src = caps[o["src"]][(site, j)]
                                e["val"] = src[:, :, h] if h is not None else src
                                if o.get("base"):
                                    bs = caps[o["base"]][(site, j)]
                                    e["bval"] = bs[:, :, h] if h is not None else bs
                            elif o["kind"] == "eraseD":
                                mu = dmeans[(site, j)][:P["n"]].flip(0)
                                mu = mu[:, h] if h is not None else mu
                                e["val"] = mu.unsqueeze(0).expand(2, *mu.shape)
                            self.ops.setdefault((site, j), []).append((v, e))
                lg = self._forward(I, len(batch))
                for ci, k in enumerate([batch[i] for i in self.capv]):
                    caps[k] = {key: t[ci] for key, t in self.cap.items()}
                lg = lg.view(len(batch), 2, -1)
                lp = torch.log_softmax(lg, -1)
                if lp_clean is None:
                    lp_clean = lp[batch.index("clean")]
                m = lg[:, :, a0] - lg[:, :, a1]                       # [k, 2]
                C = ((m[:, 0] - m[:, 1]) / 2).tolist()
                top = lg.argmax(-1)
                top1 = ((top[:, 0] == a0).float() + (top[:, 1] == a1).float()).div(2).tolist()
                kl = (lp_clean.exp().unsqueeze(0) * (lp_clean.unsqueeze(0) - lp)).sum(-1).mean(1).tolist()
                ent = (-(lp.exp() * lp).sum(-1)).mean(1).tolist()                      # side-mean entropy (nats)
                pab = (lp[:, :, a0].exp() + lp[:, :, a1].exp()).mean(1).tolist()       # side-mean p(a0)+p(a1)
                for i, k in enumerate(batch):
                    rec = dict(C=C[i], m0=m[i, 0].item(), m1=m[i, 1].item(), top1=top1[i], kl=kl[i],
                               ent=ent[i], pab=pab[i])
                    if k == "__clean_copy":
                        clean_dev = max(clean_dev, abs(rec["C"] - out["clean"]["C"]))
                    else:
                        out[k] = rec
            done.update(wave)
            pending = [k for k in pending if k not in done]
        self.ops, self.capv, self.cap = {}, [], {}
        checks = {"batch": clean_dev,
                  "identity": abs(out.pop("__id")["C"] - out["clean"]["C"]),
                  "lin_v": abs(out.pop("__lin_v_a")["C"] - out.pop("__lin_v_b")["C"]),
                  "lin_o": abs(out.pop("__lin_o_a")["C"] - out.pop("__lin_o_b")["C"])}
        return out, checks

    # whole spec --------------------------------------------------------
    def run_spec(self, text, limit=None, log=True, keep_pairs=True):
        hdr, runs, order = parse(text)
        limit = hdr["limit"] if limit is None else limit
        spec_sha = sha(text)[:12]
        res = {"spec": text, "spec_sha": spec_sha, "rev": REV, "engine": self.engine, "git": self.git,
               "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "report": hdr["report"], "tasks": {}}
        t0 = time.time()
        uses_op = any("op" in o["at"].replace("~", "") for r in runs.values() for o in r["ops"])
        dsites = sorted({(s, j) for r in runs.values() for o in r["ops"] if o["kind"] == "eraseD" for s, j, _ in o["tgts"]})
        for task in expand_tasks(hdr["task"] or ["light"], self.T):
            pairs = [p for p in (self.setup(*x) for x in self.T[task]) if p]
            if uses_op:
                pairs = [p for p in pairs if p["op"] is not None]
            if limit:
                pairs = pairs[:limit]
            pairset = sha(json.dumps([[p["prompt"], p["cues"], p["answers"]] for p in pairs]))[:12]
            dmeans = self.dataset_means(pairs, dsites) if dsites else {}
            exts = sorted({x for r in runs.values() for o in r["ops"] for x in (o["src"], o.get("base")) if x and "@" in x})
            sib = {}
            for key in exts:
                t2 = self.sibling(task, key.split("@")[1])
                p2 = [p for p in (self.setup(*x) for x in self.T[t2]) if p]
                if uses_op:
                    p2 = [p for p in p2 if p["op"] is not None]
                if key.split("@")[1].startswith("/") and p2:  # cross-family: phrase states are pair-independent
                    p2 = [p2[i % len(p2)] for i in range(len(pairs))]
                sib[key] = p2[:len(pairs)]
                if len(sib[key]) != len(pairs):
                    raise ValueError(f"{t2}: {len(sib[key])} pairs for {len(pairs)} in {task}")
            rows, chk = [], {}
            for i, P in enumerate(pairs):
                r, ck = self.run_pair(P, runs, order, dmeans, {k: v[i] for k, v in sib.items()})
                rows.append(r)
                for k, v in ck.items():
                    chk[k] = max(chk.get(k, 0.0), v)
            status = "ok" if all(v < TOL for v in chk.values()) else "check_fail"
            cl = [r["clean"]["C"] for r in rows]
            valid = [i for i, c in enumerate(cl) if abs(c) >= EPS]
            summ = {}
            for k in order:
                rel = [rows[i][k]["C"] / cl[i] for i in valid]
                mu = sum(rel) / len(rel) if rel else float("nan")
                sd = math.sqrt(sum((x - mu) ** 2 for x in rel) / max(1, len(rel) - 1)) if rel else float("nan")
                mean = lambda f: sum(r[k][f] for r in rows) / len(rows)
                summ[k] = {"rel": mu, "sem": sd / math.sqrt(max(1, len(rel))), "n_valid": len(valid),
                           "C": mean("C"), "ratio_of_means": mean("C") / (sum(cl) / len(cl)),
                           "m0": mean("m0"), "m1": mean("m1"), "top1": mean("top1"), "kl": mean("kl"),
                           "ent": mean("ent"), "pab": mean("pab")}
            res["tasks"][task] = {"n": len(rows), "n_valid": len(valid), "pairset": pairset,
                                  "C_clean": sum(cl) / len(cl),
                                  "top1_clean": sum(r["clean"]["top1"] for r in rows) / len(rows),
                                  "bias_clean": sum((r["clean"]["m0"] + r["clean"]["m1"]) / 2 for r in rows) / len(rows),
                                  "runs": summ, "checks": chk, "status": status,
                                  "pairs": rows if keep_pairs else None}
            if log:
                self._log(res, task, runs, order, hdr, limit, spec_sha)
        res["seconds"] = round(time.time() - t0, 1)
        return res

    def _log(self, res, task, runs, order, hdr, limit, spec_sha):
        os.makedirs(SPECS, exist_ok=True)
        p = os.path.join(SPECS, spec_sha + ".spec")
        if not os.path.exists(p):
            open(p, "w").write(res["spec"])
        d = res["tasks"][task]
        lock = MAP + ".lock"
        for _ in range(200):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL); break
            except FileExistsError:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"ledger lock held: {lock}")
        try:
            with open(MAP, "a") as fh:
                for k in order:
                    rid = sha(json.dumps([spec_sha, task, k, d["pairset"], self.engine, REV, limit]))[:12]
                    fh.write(json.dumps({
                        "id": rid, "t": res["time"], "task": task, "run": k, "def": runs[k]["line"],
                        "spec": spec_sha, "engine": self.engine, "git": self.git, "pairset": d["pairset"],
                        "rev": REV, "limit": limit, "n": d["n"], "C_clean": d["C_clean"], **d["runs"][k],
                        "checks": d["checks"], "status": d["status"], "supersedes": hdr["supersedes"]}) + "\n")
        finally:
            os.close(fd); os.remove(lock)


def probe(eng, text):
    """Observation only (not logged): pre-softmax scores of the last query for given heads on the clean run.
    Header: task ..., heads L25.H14, L22.H7. Per head: score at the mention (a0/a1 copies), at token 0 (sink),
    at token 1, logsumexp over all other positions, and the softmax share at the mention."""
    tasks, heads = [], []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("task "):
            tasks += [t.strip() for t in line[5:].split(",") if t.strip()]
        elif line.startswith("heads "):
            heads += [_targets(t.strip())[0] for t in line[6:].split(",") if t.strip()]
    res = {}
    for task in expand_tasks(tasks, eng.T):
        pairs = [p for p in (eng.setup(*x) for x in eng.T[task]) if p]
        acc = {f"L{j}.H{h}": [] for _, j, h in heads}
        eng.probe_heads = {}
        for _, j, h in heads:
            eng.probe_heads.setdefault(j, []).append(h)
        for P in pairs:
            eng.probe_out = {}
            eng.ops, eng.capv = {}, []
            eng._forward(torch.tensor(P["ids"], device=eng.dev), 1)
            ment = eng.posmask("a0+a1", P)
            for j, hs in eng.probe_heads.items():
                for i, h in enumerate(hs):
                    sc = eng.probe_out[j][:, i]  # [2, T]
                    other = torch.ones_like(ment); other[ment] = False; other[0] = False
                    sm = sc.softmax(-1)
                    acc[f"L{j}.H{h}"].append(dict(
                        ment=sc[:, ment].mean().item() if ment.any() else float("nan"),
                        sink=sc[:, 0].mean().item(), tok1=sc[:, 1].mean().item(),
                        lse_other=torch.logsumexp(sc[:, other], -1).mean().item(),
                        p_ment=sm[:, ment].sum(-1).mean().item() if ment.any() else float("nan"),
                        p_sink=sm[:, 0].mean().item()))
        eng.probe_heads = {}
        res[task] = {k: {f: sum(r[f] for r in v) / len(v) for f in v[0]} | {"n": len(v)} for k, v in acc.items()}
    return res

JLENS = "D:/anttiluode/MathematicalQualiaClaude2/runs/Qwen3-1.7B/jlens_Qwen3-1.7B_broad_n32.pt"


def jread(eng, req):
    """Observation only (not logged). J-lens readout head(norm(J_l h_l)) of clean residuals
    (MathematicalQualiaClaude2 broad lens, J_l = E[sum_{p'>=p} dh_L,p'/dh_l,p]).
    req: {"tasks": [...], "words": [...], "pos": {"name": "posmask spec"}, "layers": [...] (default 1..27)}.
    Per task, word, position and layer: mean log-prob and mean rank over pairs and both sides."""
    if not hasattr(eng, "J"):
        eng.J = torch.load(JLENS, map_location=eng.dev, weights_only=False)
    words = req["words"]
    wid = []
    for w in words:
        t = eng.t.encode(w, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f"word {w!r} is {len(t)} tokens")
        wid.append(t[0])
    wid = torch.tensor(wid, device=eng.dev)
    layers = req.get("layers") or list(range(1, 28))
    res = {}
    for task in expand_tasks(req["tasks"], eng.T):
        pairs = [p for p in (eng.setup(*x) for x in eng.T[task]) if p]
        acc = {}
        for P in pairs:
            I = torch.tensor(P["ids"], device=eng.dev)
            with torch.no_grad():
                hs = eng.m.model(input_ids=I, use_cache=False, output_hidden_states=True).hidden_states
                for pn, spec_ in req["pos"].items():
                    pm = eng.posmask(spec_, P)
                    for l in layers:
                        h = hs[l][:, pm].float()                                 # [2, k, d]
                        y = h @ eng.J[l].float().T
                        lp = torch.log_softmax(eng.m.lm_head(eng.m.model.norm(y.to(eng.m.lm_head.weight.dtype))).float(), -1)
                        sel = lp[..., wid]                                       # [2, k, W]
                        rank = (lp.unsqueeze(-1) > sel.unsqueeze(-2)).sum(-2).float()
                        a = acc.setdefault((pn, l), [0.0, 0.0, 0])
                        a[0] = a[0] + sel.mean((0, 1)); a[1] = a[1] + rank.mean((0, 1)); a[2] += 1
        res[task] = {pn: {str(l): {w: {"lp": (acc[(pn, l)][0][i] / acc[(pn, l)][2]).item(),
                                         "rank": (acc[(pn, l)][1][i] / acc[(pn, l)][2]).item()}
                                     for i, w in enumerate(words)} for l in layers} for pn in req["pos"]}
    return res


def table(res, top=None):
    cols = res.get("report", ["C"])
    out = []
    for task, d in res["tasks"].items():
        ck = " ".join(f"{k} {v:.0e}" for k, v in d["checks"].items())
        out.append(f"# {task} n={d['n']} valid={d['n_valid']} C_clean={d['C_clean']:.2f} [{d['status']}: {ck}]")
        items = list(d["runs"].items())
        if top:
            items = sorted(items, key=lambda kv: kv[1]["rel"])[:top]
        for k, s in items:
            vals = [f"{s['rel']:.3f}±{s['sem']:.3f}" if c == "C" else f"{c} {s[c]:.3f}" for c in cols]
            out.append(f"{k:14} " + "  ".join(vals))
    out.append(f"# {res['seconds']} s  spec {res['spec_sha']}  engine {res['engine']}")
    return "\n".join(out)


def serve(eng, port):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    gpu = threading.Lock()  # one spec on the model at a time; page and map requests stay responsive

    class H(BaseHTTPRequestHandler):
        timeout = 60  # drop idle (pre)connections instead of blocking

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
            if self.path.startswith("/probe") or self.path.startswith("/jread"):
                try:
                    with gpu:
                        code, payload = 200, (probe(eng, body) if self.path.startswith("/probe") else jread(eng, json.loads(body)))
                except Exception as e:
                    code, payload = 400, {"error": f"{type(e).__name__}: {e}"}
                data = json.dumps(payload).encode()
                self.send_response(code); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(data)
                return
            try:
                with gpu:
                    r = eng.run_spec(body, keep_pairs="pairs" in self.path, log="nolog" not in self.path)
                code, payload = 200, {"table": table(r), **r}
            except Exception as e:  # report spec errors to the caller
                code, payload = 400, {"error": f"{type(e).__name__}: {e}"}
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/graph"):
                data, ctype = open(os.path.join(HERE, "graph.html"), "rb").read(), "text/html; charset=utf-8"
            elif path == "/map":
                from graph import graph_data
                data, ctype = json.dumps(graph_data()).encode(), "application/json"
            elif path == "/tasks":
                data = json.dumps({"tasks": {k: len(v) for k, v in eng.T.items()}, "engine": eng.engine}).encode()
                ctype = "application/json"
            else:
                self.send_response(404); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    print(f"spec server on http://127.0.0.1:{port}  (POST spec text to /run)", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "serve", "parse"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--top", type=int)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--nolog", action="store_true")
    a = ap.parse_args()
    if a.cmd == "parse":
        hdr, runs, order = parse(open(a.file).read())
        print(hdr, len(order), "runs")
        for k in order[:12]:
            print(k, "=", [(o["kind"], o["tgts"][:2], o["at"], o["src"]) for o in runs[k]["ops"]])
        return
    eng = Engine(a.device)
    if a.cmd == "serve":
        serve(eng, a.port)
        return
    r = eng.run_spec(open(a.file).read(), limit=a.limit, log=not a.nolog)
    print(table(r, a.top))
    if a.out:
        json.dump(r, open(a.out, "w"))


if __name__ == "__main__":
    main()
