# Per-head attention-output swap at last for the Note/Ignore switch: B22 (against) plus B17, B21 (for). Into ignore from word.
task light@ignore:*, hard@ignore:*
report C
B22 = clean | take(L22.attn, at=last, from=clean@word)
B17 = clean | take(L17.attn, at=last, from=clean@word)
B21 = clean | take(L21.attn, at=last, from=clean@word)
H{j}.{h} = clean | take(L{j}.H{h}, at=last, from=clean@word) for j in 17..22, h in 0..15
