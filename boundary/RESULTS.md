# Computational boundary in Qwen3-1.7B: first run (30 Dec 2026)

Script `boundary.py`, analysis `analyze.py`, full printout `analysis.txt`, raw `boundary.json`.
Same protocol as `../controls.json`: 12 frames × {"", "Now "} = 24 pairs per task, residue
r = x5 − mean_sides(x5) withheld after block 5 at all positions after the cue. C = half the
side contrast of logit(answer0) − logit(answer1). Gap = C_clean − C_withheld (light 2.05,
hard 0.84). GPU run: 92 s.

Checks: clean/withheld C match controls.json to 3e-5; forward-mode JVP equals the gradient
slope at block 5 (1e-6) and ∇C_L·T_L is constant across depth (chain rule, 2e-6); the
Q/K/V/MLP path decomposition telescopes exactly (7e-7); linear slope × 16 matches real
16× returns at B19–B23 (light B19: 1.15 predicted, 1.19 real).

## 1. Slope profile: dC/dg for returning frozen r after block L (light)

| L | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|
| suffix | .188 | .149 | .072 | .015 | .008 | .002 | .000 |
| last token only | −.004 | −.004 | .001 | −.002 | .002 | .000 | −.003 |
| slow band | .164 | .129 | .083 | .034 | .022 | .017 | .004 |
| fast band | .055 | .041 | .010 | −.006 | −.011 | −.009 | −.009 |

A staircase (big steps at blocks 6–7, 10–11, 16–17, 19–20). The sharpest *relative* step is
B19→B20 (÷4.6). The slow band outlives the fast band (Ostrow's low-pass prediction).
Returning r to the last token alone does nothing at any depth for light (some effect for
hard).

## 2. Which operation spends it (path-local slopes, block 20)

| | q_mid | k_mid | v_mid | mlp_mid | cue (all paths) | drop 19→20 |
|---|---|---|---|---|---|---|
| light | .000 | .004 | **.048** | .002 | .059 | .056 |
| hard | .002 | −.003 | **.032** | .017 | .045 | .051 |

Block 19's step is mostly MLP at the context positions (light .054); block 20's is attention
*values* read from the context positions. Keys and queries carry ~nothing at linear order.
At 64× the key path does reroute (k20 recovers 0.65 / 0.74 of the gap), so routing enters
only nonlinearly.

## 3. Geometry at the step (light, medians)

| L | ‖∇C‖ mid positions | cos(∇C, frozen r) | cos(∇C, transported T) | ‖D−T‖/‖D‖ |
|---|---|---|---|---|
| 18 | .070 | .061 | .078 | .73 |
| 19 | .050 | .037 | .079 | .72 |
| 20 | .024 | .010 | .083 | .69 |
| 21 | .018 | .007 | .080 | .69 |

Both things happen at 19→20: the context positions stop being read (gradient halves) and the
frozen direction stops matching what is read (cosine ÷4) while the linearly transported
direction still matches. The nonlinear remainder rises smoothly to ~0.7 by block 15 and is
flat afterwards: no discrete nonlinear event at block 20.

## 4. Gurnee-style α sweep (embedding mixture at the cue)

No early ignition in this model. The internal projection share sharpens gradually (median
max-slope 1 → ~4 by layer 10, plateau, second rise after block 20; countries rise mainly
after block 20). The *output* is categorical: margin(α) steepness 5.2× linear (light), 12.4×
(hard).

## Reading

For this distinction, block 20's attention is the last read of the context positions (cue
and suffix), through values. After it, the information is still present in those positions
but no later operation takes it from them: its computational lifetime ends while the
information itself survives. The boundary is content transport ending, not a routing switch
and not a nonlinearity onset.

Open: which heads at block 20 do the value read; whether they are the same heads as in the
December capital transplant; other distinctions and models.

# Heads (second run, same day)

Scripts `heads.py` (+ `analyze_heads.py` → `heads_analysis.txt`) and `transplant_heads.py`
(→ `transplant_heads.txt`). The December 19 transplant (`ComputationalContinuity/transplant.py
--ops capital past`) was rerun first and reproduces exactly (capital recipient/donor hits:
B19 100/0, B20.attn 58/38, B20 46/50, B21 0/96; past never flips).

## Block 20 value read is two heads

Per-head decomposition of the block-20 V-path slope (sums to the boundary.py total to 1e-8):

| task | L20H6 | L20H12 | L20H7 | rest | total (×1000) |
|---|---|---|---|---|---|
| light | 25.2 | 28.5 | −7.9 | 2.2 | 48.0 |
| hard | 18.2 | 16.2 | −4.8 | 2.0 | 31.6 |

Erasing one head's distinction (side-mean of its output, clean run): L20H12 −23.5% of C
(light), L20H6 −19 to −25%. Others in the top set: L17H0/L17H12 (block 17 reads),
L22H15. In block 17, H12 and H13 read with opposite signs (+62/−64).

## Capital goes through a different head in the same block: L20H13

Natural capital prompts ("The capital of {Germany/China} is", 64 pairs): erasing L20H13 alone
removes 46% of the Berlin/Beijing contrast; it puts 80% of its last-token attention on the
country token. Nothing else exceeds 4%.

In the December pulse transplant, swapping only L20H13's pulse-induced output for the donor's
moves the donor-minus-recipient margin by **16.8 nats**; swapping all 16 heads of block 20
moves it 16.9. Donor capital becomes top-1 in 35% (all heads: 31%). Every other block-20 head
is below 0.05. Removing L20H13's pulse effect costs only 2.9% of the 8.4-nat lift:
it carries *which* capital, not *whether* a capital is produced. Second stage: L21H2 (4.6).

Opposite operation, same transplant: the block-20 swap goes through **L20H6 (4.4) and L20H12
(1.7)**, the same two heads as the light/hard value read (whose prompts are also "the opposite
of …"). Past tense: small, scattered shifts (≤2.4), donor never top-1.

GQA: H12 and H13 share key/value group 6 at block 20; H6 is group 3.

## Reading

The 19→20 transition seen four ways (Atlas reusability, transplant flip, Sihti residue
return, slope profile) is, for these tasks, a handful of block-20 heads moving
answer-specific content into the last position: L20H13 for subject→capital, L20H6/L20H12
for the opposite operation over context. After that move the source positions are no longer
read. Open: whether H6/H12 are "opposite" heads or context heads (test a non-opposite
disambiguation task); per-head Q/K vs V split for H13; other models.

# 2×2 control: opposite heads or context heads? (third run, same day)

`heads2.py` (unchanged heads.py analysis) on three new families; every pair passed the
clean-run screen (C_clean > 0.5); output in heads2.json / heads2_analysis.txt.

- ctx: the same 12 context intros, no "opposite": light→carry/see, light→easy/bright,
  bat (baseball/animals → hits/flies), bank (money/rivers → money/boat), hard→cut/solve,
  bright student (intelligence/colour → smart/shiny), cold person (temperature/personality
  → freezing/rude); 12 pairs each.
- opp: "The opposite of {hot/up} is" etc., no context; 6 frames × 9 pairs.
- syn: "Another word for {big/fast} is" etc., no context; 4 frames × 4 pairs.

Erasure drop of C (% of C_clean, all positions):

| task | L20H6 | L20H12 | L20H13 | L17H12 | L17H0 | L22H15 |
|---|---|---|---|---|---|---|
| light (ctx+opp) | 19.1 | 23.5 | 0.1 | 26.1 | 20.0 | 12.5 |
| hard (ctx+opp) | 25.3 | 12.0 | 0.0 | 18.2 | 11.5 | 17.6 |
| ctx, 7 tasks (range) | 1.8–10.9 | 2.8–16.6 | ≤2.2 | **15.9–28.0** | −2.2–4.8 | 9.2–25.7 |
| opp, no context | 10.5 | 9.4 | 0.0 | 4.2 | 6.5 | 5.7 |
| syn, no context | 15.8 | 13.2 | 0.1 | 4.4 | −3.1 | 10.8 |
| capital | 0.1 | 1.4 | 46.2 | 3.2 | −0.1 | 0.7 |

Block-20 V-read from the cue position (×1000): opp total 117.6 = H6 64.4 + H12 56.4
(−H7 9.2); syn 117.0 = 61.0 + 59.0. Last-token attention on the cue word: H6 0.56–0.60,
H12 0.68–0.70. Capital: 258 of which H13 238.

## Reading

Neither label fits. **L20H6/L20H12 read the operand word** (the word whose transform is the
answer) into the last position: they do it for opposite and for synonym alike, with no context
present, and they carry the whole block-20 value read there. In the light/hard prompts the
operand is "light"/"hard" in the suffix, which is why they read the *suffix* there (mass on
mid 0.50–0.75): the sense rides on the operand token, and H6/H12 pick it up from that token.

**The context head is L17H12**: 16–28% erasure in all nine context tasks (bat and bank
included, where H6/H12 barely matter), ≈4% without context. Its drop is mostly at non-last
positions (light: all 26%, last 9%), i.e. it writes the context into the ambiguous word's
position. L22H15 (and L21H4) follow it in the context tasks. L17H0 appears only when
"opposite" and context are combined (light 20%, hard 12%, opp 6.5%, ctx ≈0, syn −3), the one
candidate for something opposite-specific.

So the light/hard circuit is a chain: L17H12 writes the sense onto "light" → L20H6/H12 read
the operand into the last token → L22H15 late. The 19→20 slope step is the last point where
the returned residue can still reach the operand token before H6/H12 read it. Capital uses
the same block with a different reader: L20H13, which shares H12's key/value group, attends
to the subject entity instead of the operand.

# Chain test: L17H12 → L20H6/H12 → L22H15 (fourth run, same day)

`chain.py` / `chain_analysis.txt`: 132 pairs (light, hard, the 7 context tasks). TE = side-mean
erasure of L17H12 everywhere. Mediation by interchange: IE_x = clean run with component x taken
from the TE run; DE_x = TE run with x restored to clean.

Share of the TE drop:

| task | TE % | at operand | elsewhere | via L20H6+H12 | via L22H15 | via both | residual at operand after B19 |
|---|---|---|---|---|---|---|---|
| light | 26.1 | 0.51 | 0.46 | **0.45** | 0.20 | 0.59 | 0.51 |
| hard | 18.2 | 0.52 | 0.45 | **0.32** | 0.28 | 0.54 | 0.51 |
| 7 ctx tasks | 16–28 | 0.05–0.28 | 0.63–0.94 | 0.04–0.22 | 0.14–0.25 | 0.18–0.37 | 0.05–0.27 |

Per position, erasing L17H12 at one token and transplanting that token's block-19 residual from
the TE run give the same numbers (e.g. light: operand 11.0 vs 11.1, last 9.0 vs 9.5). The write
stays at the token it was written to through blocks 18–19, and nothing moves it sideways before
block 20.

Where L17H12 writes:
- light/hard: half on the operand ("light"/"hard"), half on the last token.
- context tasks: mostly the last token (7–13%), plus the noun the answer is about
  (bat 6.0, bank 6.1, cold "person" 7.4).

Downstream single-head mediation (blocks 18–25): L20H12 (8.2) and L20H6 (3.4) for light; L22H15
leads in all 7 context tasks (3–7%); also L18H15, L20H4. The single heads add up to well under TE.
The rest is L17H12's write at the last token reaching the output through the residual stream and
MLPs, with no further attention move.

## Reading

The chain holds where an operand exists and has to be moved. In the "opposite of light" frames,
L17H12 writes the sense onto "light". It stays there unread through B18–19, and L20H6/H12 carry
it to the last token: 0.45 of the effect for light, nearly the whole operand share (0.51). That
read is the light/hard 19→20 step: a residue returned after block 20 can no longer go
operand → last. L17H12 is not a dedicated operand writer, though: its other half goes straight
onto the prediction position. In the context tasks it writes almost entirely there, and H6/H12
matter little.

So L17H12 broadcasts context onto whichever tokens the prediction will use. Block 20 holds
readers that gather from those tokens (H6/H12: operand; H13: subject entity). The "boundary" is
the last read of a source token, so its depth depends on the task: an earlier reader means an
earlier boundary.

# Spec layer and first Q/K/V split (fifth run, same day)

`spec.py` (declarative interventions, agreed with Astra in ../hi.txt); ledger `map.jsonl`.
Parity: chain.json to 3.3e-5, boundary.json withheld to 9.5e-6. Specs: qkv_chain.spec, qkv_capital.spec.

| run (C/C_clean) | light | hard |
|---|---|---|
| TE = erase L17H12 | .739 | .818 |
| take L20H6+H12 from TE | .882 | .942 |
| take Q6+Q12 / K3+K6 from TE | .997 / 1.006 | .994 / 1.004 |
| take V3+V6 from TE | .892 | .952 |
| take V3+V6 from TE, operand token only | .905 | .953 |
| withheld W → W with V3+V6 at operand from clean | .692 → .781 | .834 → .870 |

Capital: erase L20H13 .538; its query .999; key group 6 at the country token .998; value group 6
at the country token .494; value group 6 elsewhere .999.

Reading: in every case, routing (Q, K) is the same on both sides. The block-20 heads carry the
distinction purely as the value of one source token: the operand for H6/H12, the country for H13.
Restoring those two value groups at the operand alone recovers all that block 20's values can
recover in the withheld branch (≈30% of its gap).

# Read schedules (sixth run; Astra's position traces a2e1d82 + two follow-ups)

Which heads at the last token carry Word = erase(L17.H12, at=operand), share of Word's effect
(tail_readers.spec): light L20H12 .52, L22H15 .21, L20H6 .19, L21H4 .07; hard L20H12 .33,
L22H15 .29, L20H6 .16, L22H8 .07, L23H11 .06. By block, light 70/10/12/3% at B20-23, hard 52/6/26/10%.

Capital lifetime (capital_lifetime.spec; erase the country token at B16, return the erased state
at one block). The share of the effect still at the country token after B17-26:
.97 .85 .85 .13 .06 .04 .04 .01 .01 .00. L20H13 alone at the last token carries .41.

A source position's lifetime is its read schedule. Capital is read mainly once (B20, with a small
B18 pre-read); light/hard are read at B20 (H12, H6) and again at B22 (H15), with hard leaning on
the late read.

## Capital head scan and the second read (Astra)

All 181 new ledger records passed engine checks. Percentages use losses in mean pairwise relative contrast, divided by the specified reference loss. These are separate interventions and need not sum to 100%.

**Capital** (2f925cc4df0e). Using the same B16 country erasure as capital_lifetime, we scanned all 112 heads at the last position in B17–23. L20H13 alone reproduced 41.52% of the country erasure loss, followed by L21H2 (4.38%), L22H9 (2.55%) and L18H13 (1.95%). Transplanting the entire B20 attention output at last reproduced 46.45%. Restoring clean L20H13 into the erased run rescued 77.48% of the loss. Rescue exceeded damage across all 64 pairs. The effect depends on the surrounding state.

**Light and hard** (733c1154a873, 3574afa0765c). Word erases L17H12 only at the ambiguous word. Head copies only the resulting L22H15 output at last into clean. For each projection intervention we first copied the indicated site from Word into a clean run, then copied only that run's H15 output at last into a fresh clean run. This isolates H15 from H14, which shares K7/V7. Full Q15/K7/V7 replay matched Head within 0.000012 contrast units per pair.

| Intervention through H15 | Light (% of Head loss) | Hard |
|---|---:|---:|
| Q15 | −1.47 | −1.98 |
| K7 | 2.77 | −1.59 |
| V7 | 89.04 | 101.42 |
| V7 at operand | 52.82 | 64.91 |
| V7 at last | 35.63 | 36.29 |
| V7 elsewhere | 0.39 | 0.16 |

The final token already carries some of the effect by B22. Attributing the entire H15 effect to a fresh read of the ambiguous word overstates that route. Copying H14 instead of H15 directly from Word produced an opposite signed effect (−54.1% and −40.5% of Head loss). These measurements do not identify which earlier heads supplied the final-token component.

## Opposing effects within the block 22 value group

For 24 light and 24 hard pairs, Word erases L17H12 at the operand. All figures below are **percentage points of clean contrast lost**, 100 × (1 − mean of paired contrast ratios). Negative means a gain. Runs use the existing templates and are exploratory.

**Block 21 scan** (38bc1090b214). With L20H6/H12 held clean at last in Word, isolate V7 at last through H15 as in h15_chain. Remaining loss was 0.105 for light and 0.197 for hard. Clamping all block 21 attention at last reduced those to −0.009 and 0.127. Of 16 single-head clamps, H4 reduced them most (0.094 and 0.045 points, direction consistent in 24/24 pairs per task). H15 was second (0.016 and 0.013). These are small conditional effects.

**Joint test** (14b24d2b760a, a491afa0094c). Copy V7 at the last position from Word into a clean run. Then copy the indicated head outputs at last from that run into another clean run.

| Heads or control | Light | Hard |
|---|---:|---:|
| H15 | 0.992 | 1.008 |
| H14 | −1.341 | −0.612 |
| Both together | −0.355 | 0.396 |
| Both, changing operand V7 instead | 0.981 | 1.419 |
| Both directly from Word, all inputs | 1.261 | 1.653 |

The isolated effects oppose one another on every pair. The joint last-value intervention lowers contrast in 8/24 light and 20/24 hard pairs. The joint transplant agrees with changing V7 at last alone within 0.0001 points on average. Changing only H6/H12 at block 20 as in Word before extracting the last value still gives −0.314 and 0.310 through both heads. The reverse intervention, restoring clean last V7 in Word, recovers 0.036 and 0.468 points. The sign for light therefore depends on the surrounding state. H15 carries a measurable path but its isolated effect overstates the net last-value contribution of the pair.

## Direct answer projections and cue-free controls

Run direct22.py and cue_bias.py from the repo root, each with a local Qwen3-1.7B snapshot path (70d244c). Then run read_direct22.py and plot_direct22.py. reference22.json contains per-pair contrasts extracted from the c18d8accee6c server export. The viewer opens offline.

For each side, compute the change in block 22 value group 7 after erasing L17H12 at the operand. At the final position, multiply this single-source change by the clean attention coefficient and the selected output projection. Project onto the answer unembedding difference with final RMSNorm gain and clean final RMS denominator. Take the half-difference across sides and negate it relative to clean contrast to measure loss. The direct estimate skips all subsequent residual updates. Also test unit attention and recomputing the denominator after adding the change to the final residual. Swapped end-to-end effects use their own matched baseline, direct estimates retain the clean scale.

CPU clean contrasts match the server within 0.000016. All three direct sign estimates agree with the measured direction in 384/384 comparisons (48 prompt pairs × two source positions × two attention patterns × two output slices). These comparisons reuse prompts. For native heads, the measured loss magnitude exceeds the fixed-scale estimate in 192/192 cases, median ratio 2.24. This compares two readouts, without attributing amplification to any specific downstream operation. Opposing answer projections alone cannot establish suppression of copied tokens.

Six unframed prompts favor dark over heavy (mean heavy minus dark −6.99) and soft over easy (mean soft minus easy +1.57). Replacing the cue with “something” preserves those preferences in all 24 frames per task. A positive half-difference between the two cued logit margins occurs in 16/24 light and 17/24 hard pairs after B16, then 24/24 each after B17. A positive difference means cue sensitivity even if both prompts prefer the same answer. Intermediate logit lenses cannot date the first internal encoding of the cue. Neither equal starting probabilities nor a spontaneous symmetry-breaking event follows from these observations.

## Where the answer mention matters

Open priming.html. For each of 24 matched variants, average the answer0 minus answer1 margin over both senses. Subtract the result with answer1 mentioned from that with answer0 mentioned, then average the 24 differences. This measures answer priming in logits. Graph edges based on C do not represent this metric.

| Intervention | light | hard |
|---|---:|---:|
| Clean | 9.69 | 8.91 |
| Zero all block 0 values at mention | −0.48 | 0.29 |
| Copy only that run’s block 0 attention output at mention into clean | 0.14 | 0.27 |
| Copy outputs everywhere except mention | 9.45 | 8.91 |
| Scale mention values to 25% | 6.07 | 5.11 |
| Scale to 50% | 10.14 | 8.76 |
| Zero preceding token (“word”) instead | 3.99 | 2.84 |
| Zero following period instead | 9.33 | 9.35 |

B0 had the largest effect among 28 single-block interventions (ab4b29bcded8). Changing only the mention’s B0 attention output reduced the gap in all 24 variants per task. No individual head transplant reduced the mean by more than 0.40 logits (b5cd2bdf6f23). With all mention values muted, restoring only the clean H3 output there gave 2.36/1.90. The strongest single restorations were H12 for light (4.55) and H5 for hard (3.80). Scaling and neighbor controls use position 3 for the mention in the fixed prefix (44dc468b1ef9). This establishes sensitivity to the local block 0 update under substantial perturbation. Zeroing may disrupt general encoding of the token, and the preceding-token result limits claims of specificity to the answer word.

## Note versus Ignore at block 25

Open frames.html. The same 12 templates and two prefix variants were used for each task. Priming is the shift in the mean answer margin when the mention changes from answer1 to answer0, averaging both senses. Earlier block readouts are logit lens estimates. Run frame_lens.py with the cached Qwen3-1.7B snapshot path, then build_frames.py. The viewer combines CPU traces with checked specs ab4b29bcded8, 89441bfe107b and 99d66f3cbce3. The first two scan 28 blocks, the third follows up blocks 17 and 25 on the same prompts.

Zero all values at the mention in block 25. Copy just one resulting head output at the prediction position into a clean run. Each entry below is the change from clean priming in logits. Negative means the intervention reduced priming.

| Frame | Clean gap | H14 | H15 | All B25 heads at last |
|---|---:|---:|---:|---:|
| light Note | 9.69 | −2.30 | +1.36 | −0.86 |
| light Ignore | 0.23 | −0.82 | +1.91 | +1.14 |
| hard Note | 8.91 | −2.09 | +0.77 | −2.31 |
| hard Ignore | −1.14 | −0.61 | +1.64 | +0.82 |

H14 removal lowers and H15 removal raises the gap in every variant of each condition (frame_bias.json holds the underlying side-averaged margins). The same head indices at B22 have separate weights. Other heads contribute too, particularly B25 H12 for hard. Under Ignore, B25 H14 attention to the mention falls from 20.3% to 5.3% for light and 19.8% to 4.3% for hard. H15 rises from 12.2% to 14.0% and 9.8% to 13.0%. The changed instruction can also change the values and later computations. These observations alone cannot attribute the switch to attention weights or establish a general copy-suppression circuit.

## Locating the Note / Ignore switch

Open switch.html. Run boundary/build_switch.py to rebuild from switch_pairs.json. The latter is a compact export of per-frame priming gaps from /run?pairs for specs 81ea4c5207a9, e1e179fe2f67 and 91dba1b2e2a7 in that order. Priming is the shift in the answer margin from changing the earlier mention from answer1 to answer0, averaged over both sense cues. All swaps here concern the final position unless stated otherwise.

For Note into Ignore, swapping only the B25 H14 query moves priming by +0.81/+0.40 logits (light/hard). Swapping the mention's key alone moves it +1.21/+1.62, other keys together +0.05/−0.02. Reversing the mention swap gives −1.04/−1.48. Key effects are isolated through H14 by a second transplant. Both sides of the lookup matter. This does not locate where the earlier token acquired its instruction dependence.

The full difference is 9.46/10.06 logits. Transplanting all 28 attention outputs at last reproduces the donor gap within 0.00008 on every pair. This is a pipeline check because the final input token is shared and MLPs are position-wise. Across all six orders for adding groups, mean marginal contributions in logits are 1.78/1.52 for B0–16, 4.89/4.54 for B17–24, and 2.79/4.00 for B25–27. These Shapley allocations depend on the chosen groups, baseline and intervention. All other attention outputs transplanted without L25H14 already recover 8.18/8.39 logits. The head's marginal contribution then falls to 1.28/1.66 from 2.67/2.82 alone.

The exploratory combination B17 + B21 + L25H14 moves the gap 5.09/5.82. Swapping B22 alone pushes against the switch for all 24 variants per task in both directions. The 12 templates and prefixed copies are related observations. Opposite shifts do not by themselves establish a dedicated inhibition circuit.

## Ledger correction (2026-12-30)

108 rows of spec e6ef026cec95 were produced by a server still running the pre-`k=` engine, which ignored `k`. They were
deleted from map.jsonl before commit, against the append-only rule (Astra's Q4). The spec was rerun on engine
e9cea5724448 and those rows are the ones in the ledger. Future corrections append records with `supersedes`.

## Late-MLP damping at the last position (L25–27)

Measure: c = share of a direct push at the last token that MLPs 25–27 remove (c = −M/D, D = push − MLP response).
Earlier entries quoted r = M/net push; r = −c/(1−c) exaggerates near c = 1 and should not be used.
- c is bounded: 0.24–0.76 over 56 task-level points, median 0.55; per pair 1344/1344 in (0, 1), median 0.56.
- MLPs 17–24 amplify pushes at the last position; only 25–27 damp, whichever direction the push points.
- c rises ~0.02 per logit the push goes toward the mentioned answer (d) and ~0.02–0.04 per logit the answer already
  leaned there (s0). c ~ s0 + d: R² 0.70 per pair, 0.84–0.89 with task identity.
- Clean entropy adds 0.04–0.05 R² within each context, but ≤ 0.005 once task identity is in: the entropy effect is
  mostly between tasks. What else distinguishes tasks is open.
Specs: mlp_split, mlp_difflin, mlp_state, state_ign, state_note; reanalyses observer_refit.py, pair_refit.py.
