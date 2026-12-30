"""Ledger (map.jsonl) -> causal graph data, and a static graph page.

Rules (agreed in ../hi.txt):
  * only records with status "ok" that no other record supersedes;
  * a node's total effect (TE) comes from a run that is a single erase of that node; it is shown
    on the node, never as an edge;
  * an edge S -> M exists only where a tested mediation record exists:
      IE  clean | take(M, from=X)          X = a single erase of S;  share = (1-rel) / TE_S
      DE  X | take(M, from=clean)          share restored = 1 - (1-rel) / TE_S
    never inferred from two erasures.
Each spec's full text is read from specs/<sha>.spec, so inherited ops are reconstructed.

    py -3.13 graph.py            writes graph_static.html (no server, Run disabled)
    py -3.13 spec.py serve       serves the live page at http://127.0.0.1:8766/
"""

import json, os, re
from spec import parse, MAP, SPECS, HERE, NHEADS

ERASES = ("erase", "erase0", "eraseD")


def load(path=MAP):
    if not os.path.exists(path):
        return []
    recs = [json.loads(l) for l in open(path) if l.strip()]
    sup = {r["supersedes"] for r in recs if r.get("supersedes")}
    return [r for r in recs if r.get("status") == "ok" and r["id"] not in sup]


def tokens(tgts):
    """Spec target tokens, compressing complete head sets to *."""
    out, seen = [], set()
    for s, j, h in tgts:
        if (s, j) in seen:
            continue
        if s == "resid":
            out.append(f"resid[{j}]")
        elif h is None:
            out.append(f"L{j}.{s}")
        else:
            hs = sorted(h2 for s2, j2, h2 in tgts if (s2, j2) == (s, j))
            p = "H" if s == "head" else s
            if len(hs) == NHEADS[s]:
                out.append(f"L{j}.{p}*"); seen.add((s, j))
            else:
                out.append(f"L{j}.{p}{h}")
    return list(dict.fromkeys(out))


def label(toks):
    out, prev = [], None
    for t in toks:
        m = re.match(r"(L\d+\.)(.*)", t)
        if m and m.group(1) == prev:
            out.append(m.group(2))
        else:
            out.append(t)
            prev = m.group(1) if m else None
    return "+".join(out)


def graph_data(path=MAP):
    recs = load(path)
    groups = {}
    for r in recs:
        groups.setdefault((r["spec"], r["task"], r["pairset"], r["engine"]), {})[r["run"]] = r
    tasks = {}
    for (spec, task, pairset, engine), runs in groups.items():
        p = os.path.join(SPECS, spec + ".spec")
        if not os.path.exists(p):
            continue
        _, defs, _ = parse(open(p).read())
        G = tasks.setdefault(task, {"nodes": {}, "edges": {}, "other": []})
        meta = {"spec": spec, "pairset": pairset, "engine": engine}

        def node(op):
            toks = tokens(op["tgts"])
            key = label(toks) + "@" + op["at"]
            return G["nodes"].setdefault(key, {
                "id": key, "label": label(toks), "tokens": toks, "at": op["at"],
                "block": max(j for _, j, _ in op["tgts"]), "te": []})

        te = {}
        for name, r in runs.items():
            ops = defs[name]["ops"] if name in defs else None
            if ops and len(ops) == 1 and ops[0]["kind"] in ERASES:
                n = node(ops[0])
                n["te"].append({"kind": ops[0]["kind"], "eff": 1 - r["rel"], "sem": r["sem"], "n": r["n"],
                                "id": r["id"], "def": r["def"], "kl": r.get("kl"), **meta})
                te[name] = (n, r)
        for name, r in runs.items():
            if name in te or name not in defs:
                continue
            ops = defs[name]["ops"]
            last = ops[-1] if ops else None
            kind = None
            if last and last["kind"] == "take" and len(ops) == 1 and last["src"] in te:
                kind, src = "IE", last["src"]
            elif last and last["kind"] == "take" and last["src"] == "clean" and len(ops) >= 2:
                base = [b for b in te if defs[b]["ops"] == ops[:-1]]
                if base:
                    kind, src = "DE", base[0]
            if not kind:
                G["other"].append({"run": name, "def": r["def"], "rel": r["rel"], "sem": r["sem"], "id": r["id"], **meta})
                continue
            sn, sr = te[src]
            tot = 1 - sr["rel"]
            m = node(last)
            eff = 1 - r["rel"]
            share = (eff / tot if kind == "IE" else 1 - eff / tot) if abs(tot) > 1e-9 else None
            ek = sn["id"] + " -> " + m["id"]
            e = G["edges"].setdefault(ek, {"src": sn["id"], "dst": m["id"], "IE": None, "DE": None})
            e[kind] = {"share": share, "rel": r["rel"], "sem": r["sem"], "te": tot, "id": r["id"],
                       "def": r["def"], "src_def": sr["def"], "n": r["n"], **meta}
    for G in tasks.values():
        G["nodes"] = list(G["nodes"].values())
        G["edges"] = list(G["edges"].values())
    return {"tasks": tasks, "records": len(recs)}


def write_static(out=os.path.join(HERE, "graph_static.html")):
    html = open(os.path.join(HERE, "graph.html"), encoding="utf-8").read()
    data = json.dumps(graph_data()).replace("</", "<\\/")
    html = html.replace("<!--EMBED-->", f"<script>window.EMBED = {data};</script>")
    open(out, "w", encoding="utf-8").write(html)
    return out


if __name__ == "__main__":
    d = graph_data()
    print(d["records"], "ok records;", {t: (len(g["nodes"]), len(g["edges"])) for t, g in d["tasks"].items()})
    print("wrote", write_static())
