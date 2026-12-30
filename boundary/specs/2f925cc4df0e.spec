task capital
report C
Cty = clean | erase(resid[16], at=cue)
R{j}.{h} = clean | take(L{j}.H{h}, at=last, from=Cty) for j in 17..23, h in 0..15
Block{j} = clean | take(L{j}.attn, at=last, from=Cty) for j in 17..23
No13 = Cty | take(L20.H13, at=last, from=clean)
