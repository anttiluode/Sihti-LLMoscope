"""2x2 control for the block-20 heads.

light/hard in heads.json = context sense + "opposite of" operation.
Here:
  ctx   context sense, no "opposite"  (same context intros, other operations)
  opp   "opposite of", no context     (answer fixed by the cue word itself)
  syn   "another word for", no context (word -> associate, non-opposite control)
Each prompt pair is screened on the clean run: kept only if C_clean > 0.5
(the model gets both sides right in the intended direction), then the
heads.py analysis (V-read attribution + per-head erasure) is run unchanged.
"""

import json, time, argparse
import torch
from heads import HeadRig

INTROS = ["When we talk about {}, ", "In terms of {}, ", "For {}, ", "Considering {}, ",
          "Think about {}. ", "The subject is {}. ", "The category is {}. ", "Here we mean {}. ",
          "Use the sense of {}. ", "A question about {}: ", "Focus on {}. ", "This is about {}. "]


def ctx_prompt(intro, tail):
    if intro.endswith(". "):
        tail = tail[0].upper() + tail[1:]
    return intro + tail


CTX = [  # (name, tail, cues, answers)
    ("light_use", "something light is easy to", ["weight", "brightness"], ["carry", "see"]),
    ("light_is", "a light object is", ["weight", "brightness"], ["easy", "bright"]),
    ("bat", "a bat is something that", ["baseball", "animals"], ["hits", "flies"]),
    ("bank", "the bank is where you keep your", ["money", "rivers"], ["money", "boat"]),
    ("hard_use", "something hard is difficult to", ["texture", "difficulty"], ["cut", "solve"]),
    ("bright_use", "a bright student is very", ["intelligence", "colour"], ["smart", "shiny"]),
    ("cold_use", "a cold person is", ["temperature", "personality"], ["freezing", "rude"]),
]

OPP_FRAMES = ["The opposite of {} is", "What is the opposite of {}? Answer:",
              "Q: Give the opposite of {}.\nA:", "The antonym of {} is",
              "The word that means the opposite of {} is", "Opposite of {}:"]
OPP_PAIRS = [("hot", "up", "cold", "down"), ("big", "fast", "small", "slow"),
             ("black", "open", "white", "closed"), ("happy", "early", "sad", "late"),
             ("high", "old", "low", "young"), ("wet", "rich", "dry", "poor"),
             ("full", "strong", "empty", "weak"), ("left", "true", "right", "false"),
             ("light", "hard", "dark", "soft")]

SYN_FRAMES = ["Another word for {} is", "A synonym of {} is", "Q: Give a synonym for {}.\nA:",
              "The word {} means roughly the same as"]
SYN_PAIRS = [("big", "fast", "large", "quick"), ("happy", "smart", "glad", "clever"),
             ("begin", "end", "start", "finish"), ("small", "angry", "tiny", "mad")]


def screen(rig, prompt, cues, answers):
    s = rig.setup(prompt, cues, answers)
    if s is None:
        return None
    ids, c, aid = s
    I = torch.tensor(ids, device=rig.dev)
    rig.reset(); rig.oadd = {}; rig.oerase = {}
    with torch.no_grad():
        lg = rig.m(input_ids=I, use_cache=False).logits[:, -1]
    m = lg[:, aid[0]] - lg[:, aid[1]]
    return float((m[0] - m[1]) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="heads2.json")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    t0 = time.time()
    rig = HeadRig(a.device)
    jobs = {}
    for name, tail, cues, ans in CTX:
        jobs["ctx:" + name] = [(ctx_prompt(i, tail), cues, ans) for i in INTROS for p in [""]]
    jobs["opp"] = [(f, [A, B], [a_, b_]) for f in OPP_FRAMES for A, B, a_, b_ in OPP_PAIRS]
    jobs["syn"] = [(f, [A, B], [a_, b_]) for f in SYN_FRAMES for A, B, a_, b_ in SYN_PAIRS]
    res, scr = {}, {}
    for k, js in jobs.items():
        rows, sc = [], []
        for p, cues, ans in js:
            c = screen(rig, p, cues, ans)
            sc.append([p, cues, ans, c])
            if c is not None and c > a.thr:
                rows.append(rig.heads(p, cues, ans))
        res[k], scr[k] = rows, sc
        ok = sum(1 for x in sc if x[3] is not None and x[3] > a.thr)
        bad = sum(1 for x in sc if x[3] is None)
        print(k, "kept", ok, "of", len(sc), "untokenisable", bad, round(time.time() - t0, 1), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"rows": res, "screen": scr}, fh)


if __name__ == "__main__":
    main()
