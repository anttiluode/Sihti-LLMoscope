# Sihti-LLMoscope

A computational equalizer for frozen Qwen3-1.7B. Click a token, move through its 56 attention and MLP updates, interrupt a forward pass and compare alternative returns. The field controls in PhiWorld2 inspired the interface. Sihti supplies the saved residue and SihtiStack the distinction between bookkeeping and a causal return.

## Start here

Open **index.html** alongside demo.js and lab.js. No network or GPU needed for replay. Select B19, choose Withheld, then Size matched. Click the last token at block 20 and step between attention and MLP. Switch from Write difference to State difference to see the intervention itself. Change to B20 to delay the return one more block. The recorded study at the bottom compares groups of prompts independently of the current trace.

For live work run one GPU process at a time from this directory. Tested on Windows, Python 3.13, RTX 3060, torch 2.7.1+cu118 and the versions in requirements.txt. Install the CUDA build of torch appropriate for your machine first. Requires a cached Hugging Face Qwen/Qwen3-1.7B snapshot at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. The engine is offline-only and uses FP32 eager attention. No model weights included.

    py -3.13 serve.py

Open http://127.0.0.1:8765/ after Ready. Stop with Ctrl+C. Agents can POST JSON to /run on that loopback address. The server serializes runs. Alternatively, pipe JSON lines to scope.py, one result per line, loading the model once.

    '{}' | py -3.13 scope.py

Example requests (one per line)

    {"end":19,"controls":true,"detail":false}
    {"prompt":"When we talk about {}, the opposite of hard is","cues":["texture","difficulty"],"answers":["soft","easy"],"end":20}
    {"prompt":"When we talk about weight, the opposite of light is","region":[4,4],"source":"attention","bands":[1,0.5,0],"start":5,"end":15,"gain":1,"head":3}

The literal {} is the cue slot. Pair extraction requires equal length prompts differing by one token. For a single prompt omit the slot and use state, attention or mlp. The two batch entries then duplicate the same input. Specify an inclusive zero-based range or last/all. Without a cue, cue defaults to token zero. Answers are compared as single tokens with one leading space. Limit 96 tokens, fewer on smaller GPUs. Use detail=false for fast sweeps. Inspect errors in the error field.

## What changes

At the end of block start (zero-based), remove r from selected positions. In pair mode r starts as each state minus the two-prompt mean. Other sources use the full residual state, attention output projection or MLP output of that block. Removing a write after the block leaves computations already performed inside that block intact. No weights change.

For source Z, fast, middle and slow use Z−avg2, avg2−avg8 and avg8. These trailing means repeat the first token at the left edge. Weight and add the three before applying the position mask. Bands overlap spectrally. They sum to Z at unity. They do not identify semantic frequencies.

The clean and withheld runs proceed together. At end the current gap D = clean − withheld is approximately r + A + M, where A and M sum clean minus withheld attention and MLP writes from start+1 through end. A and M depend on each other. Returning their sums tests sufficiency at a later location, not independent causal attribution. All other branches follow the withheld path until a single patch after end. Subsequent computation runs normally. Gain multiplies the patch, including reconstruction controls. Use 1 for the standard experiment.

- frozen returns r. scaled returns its direction with each token length set to the current gap length. random uses a seeded Gaussian direction with that length wherever r is nonzero. These last two controls require a clean reference.
- invert subtracts r again. swap uses the other prompt’s r, equivalent to inversion for an unfiltered symmetric pair up to rounding.
- attention and mlp return A or M. frozen+A and frozen+M add the corresponding component to r.
- last returns D at the last token alone. evolving returns all D. Full restoration is an oracle check. At block 27 even last fixes the readout by construction.
- controls=true adds the negative size-matched direction and fixed multiples of r. sweep=true adds each individual block's missed write at the common return depth. Neither replays earlier routes.

## First study

We reused SihtiSurfer’s 12 templates with and without “Now ”. Each pair changes weight to brightness for light or texture to difficulty for hard. Extract after B5 at all positions following the cue. A pair scores if heavy beats dark for weight and dark beats heavy for brightness. For hard use soft and easy. Top 1 requires both intended tokens to rank first in the whole vocabulary. No generation or sampling.

| Light, pairs out of 24 | B19 | B20 | B21 | B22 | B23 |
|---|---:|---:|---:|---:|---:|
| Clean |23|23|23|23|23|
| Withheld |8|8|8|8|8|
| Frozen |9|8|8|8|8|
| Size matched |20|12|11|11|8|
| Random |9|11|9|9|8|
| Fixed 64× |23|19|16|16|10|
| Current final token only |20|23|23|23|23|

At B19, matching size rescues many forced choices. The gain depends strongly on depth. At B23 the original direction at matched size offers no aggregate improvement. For hard the baseline is 24, withholding leaves 19 and matching size at B19 yields 23. The two tasks have very different headroom.

**Choice and generation diverge.** On light at B19, clean, matched and 64× score 23, 20 and 23 by forced choice but only 5, 7 and 4 by joint top 1. The M19-only difference returned at B19 scores 18 forced choices in the exploratory sweep. This is a lead for a within-block intervention. It does not locate a semantic circuit.

The templates are related and reused. Two words, one random seed and a post hoc gain grid do not establish generalization. A clean-reference patch can import the answer. A stronger follow-up would fix gains on training templates, test unseen senses and compare multiple random and shuffled directions at identical norms. Independently patch the inputs and outputs of attention and MLP within block 20.

## Reproduction and data

Run study.py then controls.py then audit.py. The first builds study.json (144 paired runs including the B19 write sweep). The second builds controls.json (240 paired runs, including repeated depths) and demo.js. The CPU audit checks decomposition, reconstruction and attention rows and embeds summary counts into demo.js. Overlapping table entries use controls.json. The HTML has 9 paired captures and 3 single-prompt captures. Only the server runs new prompts. To recheck packaged results run python audit.py.

Arrays follow modes order. margin is [branch,side] final answer A minus B logit. top lists the top four decoded tokens. trace[branch][2*block + phase][side] contains one final-position readout followed by three token-length arrays of L2 norms (clean state gap, clean write gap, raw write). Phase 0 is after attention, 1 after MLP including any boundary patch. Intermediate readouts use final RMSNorm and unembedding. routes[branch][block][side][destination][source] records the selected head’s softmax weights. neurons uses the same first four indices and records the largest absolute input channel to down_proj. Neither statistic proves causal influence. check reports relative decomposition error, norms of r, A, M and D, then flattened A–M cosine. Display data are rounded. The export contains summaries, not full hidden tensors.

Research context from the local 1063 collection included the abstracts of Same Text, Different Bindings (2612.12618v1), WhiteMatter (2608.18486v2) and Projective Steering of In Situ-Identified Attention Heads (2611.38708v1). These motivate separating contextual state, depth and routing. This experiment does not implement those papers.
