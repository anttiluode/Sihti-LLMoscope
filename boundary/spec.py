"""spec.py: declarative interventions on Qwen3-1.7B pair prompts.

A spec file is a list of runs. Every run starts from the clean model (or from another run's
ops) and applies operations. Readout: C = half the side contrast of
logit(answer0) - logit(answer1) at the last token, reported as C/C_clean.

    task light, ctx:bat          # task sets (see TASKS); several allowed
    limit 4                      # pairs per task (0 = all)
    TE    = clean | erase(L17.H12)
    IE_20 = clean | take(L20.H6, L20.H12, from=TE)
    DE_20 = TE    | take(L20.H6, L20.H12, from=clean)
    r19   = clean | take(resid[19], from=TE, at=op)
    W     = clean | erase(resid[5], at=suffix)        # = Sihti withheld branch
    IE{j}.{h} = clean | take(L{j}.H{h}, from=TE) for j in 18..25, h in 0..15

Targets   Lj.Hh   head h of block j (its slice of the o_proj input)
          Lj.H*   all 16 heads of block j
          resid[j] residual stream after block j
Ops       erase(T.., at=P)         replace by the mean over the pair's two sides
          take(T.., from=R, at=P)  replace by the value the same site had in run R
          scale(T.., k, at=P)      multiply by k
Positions all (default) | last | cue | op (operand word) | mid (cue+1..last-1) |
          suffix (cue+1..last) | integer (negative = from end); join with +, e.g. op+last;
          ~P = complement, e.g. ~op
Ops apply in the order written; at one block, heads come before resid.

Every job is batched (variants x 2 sides), in waves ordered by take-dependencies.
Checks run on every pair: a clean copy rides in every batch (batch invariance), and
clean | take(resid[14], L14.H*, from=clean) must equal clean (identity).
Each (task, run) result is appended to map.jsonl.

CLI:    py -3.13 spec.py run chain.spec [--limit N] [--out x.json]
Server: py -3.13 spec.py serve [--port 8766]   then POST the spec text to /run
"""

import re, os, sys, json, time, math, itertools, argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from boundary import MODEL, REV  # noqa: E402

NH, HD, NL = 16, 128, 28
MAXV = 64  # variants per batch
MAP = os.path.join(HERE, "map.jsonl")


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
TGT = re.compile(r"^L(\d+)\.H(\d+|\*)$|^resid\[(\d+)\]$")


def _targets(tok):
    m = TGT.match(tok)
    if not m:
        return None
    if m.group(3) is not None:
        return [("resid", int(m.group(3)), None)]
    j = int(m.group(1))
    hs = range(NH) if m.group(2) == "*" else [int(m.group(2))]
    return [("head", j, h) for h in hs]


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
    if not m or m.group(1) not in ("erase", "take", "scale"):
        raise ValueError(f"bad op: {txt}")
    kind, args = m.group(1), _split(m.group(2))
    op = {"kind": kind, "tgts": [], "at": "all", "src": None, "k": None}
    for a in args:
        if "=" in a:
            key, val = [x.strip() for x in a.split("=", 1)]
            if key == "from":
                op["src"] = val
            elif key == "at":
                op["at"] = val
            elif key == "k":
                op["k"] = float(val)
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
    return op


def _rng(s):
    a, b = [int(x) for x in s.split("..")]
    return range(a, b + 1) if a <= b else range(a, b - 1, -1)


def parse(text):
    hdr = {"task": [], "limit": 0}
    runs = {"clean": {"ops": [], "line": "clean"}}
    order = []
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("task "):
            hdr["task"] += [t.strip() for t in line[5:].split(",") if t.strip()]
            continue
        if line.startswith("limit "):
            hdr["limit"] = int(line[6:]); continue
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
            parts = [p.strip() for p in rhs.split("|")]
            base = parts[0]
            if base not in runs:
                raise ValueError(f"{name}: unknown base run {base!r}")
            ops = list(runs[base]["ops"]) + [parse_op(p) for p in parts[1:]]
            for o in ops:
                if o["src"] and o["src"] not in runs and o["src"] != name:
                    raise ValueError(f"{name}: take from unknown run {o['src']!r} (define it above)")
            runs[name] = {"ops": ops, "line": ln}
            order.append(name)
    return hdr, runs, order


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
        self.ops = {}     # ("head"|"resid", j) -> [(variant, op)]
        self.capv = []    # variant indices whose sites are captured
        self.cap = {}     # (site, j) -> tensor [len(capv), 2, T, ...]
        for j, l in enumerate(self.m.model.layers):
            l.self_attn.o_proj.register_forward_pre_hook(self._head_hook(j))
            l.register_forward_hook(self._resid_hook(j))
        self.T = task_sets()

    # hooks -------------------------------------------------------------
    def _apply(self, y, site, j):
        lst = self.ops.get((site, j))
        if lst:
            y = y.clone()
            for v, o in lst:
                pm, h = o["pm"], o["h"]
                idx = (v, slice(None), pm, h) if site == "head" else (v, slice(None), pm)
                if o["kind"] == "erase":
                    cur = y[idx]
                    y[idx] = cur.mean(0, keepdim=True).expand_as(cur)
                elif o["kind"] == "take":
                    y[idx] = o["val"][:, pm]
                else:
                    y[idx] = y[idx] * o["k"]
        if self.capv:
            self.cap[(site, j)] = y[self.capv].detach().clone()
        return y

    def _head_hook(self, j):
        def f(mod, args):
            x = args[0]
            B, T, _ = x.shape
            y = self._apply(x.view(B // 2, 2, T, NH, HD), "head", j)
            return (y.reshape(B, T, -1),)
        return f

    def _resid_hook(self, j):
        def f(mod, args, out):
            tup = isinstance(out, tuple)
            x = out[0] if tup else out
            B, T, d = x.shape
            y = self._apply(x.view(B // 2, 2, T, d), "resid", j).reshape(B, T, d)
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
        return dict(ids=ids, cue=c, n=n, aid=[a[0] for a in aid], op=op, prompt=prompt)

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
            else:
                pm[int(part)] = True
        return pm

    # one pair, all runs ------------------------------------------------
    def run_pair(self, P, runs, order):
        I = torch.tensor(P["ids"], device=self.dev)
        need = {o["src"] for r in runs.values() for o in r["ops"] if o["src"]}
        names = ["clean"] + [k for k in order if k != "clean"]
        hidden = {"__id": parse_op("take(resid[14], L14.H*, from=clean)")}
        allruns = {k: runs[k]["ops"] for k in names}
        allruns["__id"] = [hidden["__id"]]
        need.add("clean")
        done, caps, C = set(), {}, {}
        pending = list(allruns)
        clean_dev = 0.0
        while pending:
            wave = [k for k in pending if all(o["src"] in done for o in allruns[k] if o["src"])]
            if not wave:
                raise ValueError(f"circular take dependencies among {pending}")
            for s in range(0, len(wave), MAXV):
                chunk = wave[s:s + MAXV]
                batch = chunk + (["__clean_copy"] if "clean" in done else [])
                self.ops, self.capv = {}, [i for i, k in enumerate(batch) if k in need]
                for v, k in enumerate(batch):
                    for o in allruns.get(k, []):
                        pm = self.posmask(o["at"], P)
                        for site, j, h in o["tgts"]:
                            e = dict(kind=o["kind"], pm=pm, h=h, k=o["k"])
                            if o["kind"] == "take":
                                src = caps[o["src"]][(site, j)]
                                e["val"] = src[:, :, h] if site == "head" else src
                            self.ops.setdefault((site, j), []).append((v, e))
                self.cap = {}
                with torch.no_grad():
                    h = self.m.model(input_ids=I.repeat(len(batch), 1), use_cache=False).last_hidden_state
                    lg = self.m.lm_head(h[:, -1])
                m = (lg[:, P["aid"][0]] - lg[:, P["aid"][1]]).view(-1, 2)
                cv = ((m[:, 0] - m[:, 1]) / 2).tolist()
                for ci, k in enumerate([batch[i] for i in self.capv]):
                    caps[k] = {key: t[ci] for key, t in self.cap.items()}
                for k, c in zip(batch, cv):
                    if k == "__clean_copy":
                        clean_dev = max(clean_dev, abs(c - C["clean"]))
                    else:
                        C[k] = c
            done.update(wave)
            pending = [k for k in pending if k not in done]
        self.ops, self.capv, self.cap = {}, [], {}
        checks = {"batch": clean_dev, "identity": abs(C.pop("__id") - C["clean"])}
        return C, checks

    # whole spec --------------------------------------------------------
    def run_spec(self, text, limit=None, log=True, keep_pairs=True):
        hdr, runs, order = parse(text)
        limit = hdr["limit"] if limit is None else limit
        res = {"spec": text, "rev": REV, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": {}}
        t0 = time.time()
        for task in expand_tasks(hdr["task"] or ["light"], self.T):
            pairs = [p for p in (self.setup(*x) for x in self.T[task]) if p]
            if any(o["at"] != "all" and "op" in o["at"] for r in runs.values() for o in r["ops"]):
                pairs = [p for p in pairs if p["op"] is not None]
            if limit:
                pairs = pairs[:limit]
            rows, chk = [], {"batch": 0.0, "identity": 0.0}
            for P in pairs:
                C, ck = self.run_pair(P, runs, order)
                rows.append(C)
                for k in chk:
                    chk[k] = max(chk[k], ck[k])
            summ = {}
            for k in order:
                rel = [r[k] / r["clean"] for r in rows]
                mu = sum(rel) / len(rel)
                sd = math.sqrt(sum((x - mu) ** 2 for x in rel) / max(1, len(rel) - 1))
                summ[k] = {"rel": mu, "sem": sd / math.sqrt(len(rel)), "C": sum(r[k] for r in rows) / len(rows)}
            res["tasks"][task] = {"n": len(rows), "C_clean": sum(r["clean"] for r in rows) / len(rows),
                                  "runs": summ, "checks": chk, "pairs": rows if keep_pairs else None}
            if log:
                with open(MAP, "a") as fh:
                    for k in order:
                        fh.write(json.dumps({"t": res["time"], "task": task, "run": k, "def": runs[k]["line"],
                                             "n": len(rows), **summ[k], "rev": REV}) + "\n")
        res["seconds"] = round(time.time() - t0, 1)
        return res


def table(res, top=None):
    out = []
    for task, d in res["tasks"].items():
        ck = d["checks"]
        out.append(f"# {task} n={d['n']} C_clean={d['C_clean']:.2f} checks: batch {ck['batch']:.1e} identity {ck['identity']:.1e}")
        items = list(d["runs"].items())
        if top:
            items = sorted(items, key=lambda kv: kv[1]["rel"])[:top]
        for k, s in items:
            out.append(f"{k:14} {s['rel']:.3f} ±{s['sem']:.3f}")
    out.append(f"# {res['seconds']} s")
    return "\n".join(out)


def serve(eng, port):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
            try:
                r = eng.run_spec(body, keep_pairs="pairs" in self.path)
                code, payload = 200, {"table": table(r), **r}
            except Exception as e:  # report spec errors to the caller
                code, payload = 400, {"error": f"{type(e).__name__}: {e}"}
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            data = json.dumps({"tasks": {k: len(v) for k, v in eng.T.items()}}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(data)

    print(f"spec server on http://127.0.0.1:{port}  (POST spec text to /run)", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()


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
