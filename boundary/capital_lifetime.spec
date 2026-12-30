# Lifetime of the country token's content: erase it at B16, then return the erased state at one block.
task capital
report C, top1
Cty = clean | erase(resid[16], at=cue)
Source{j} = clean | take(resid[{j}], at=cue, from=Cty) for j in 16..26
Final{j} = clean | take(resid[{j}], at=last, from=Cty) for j in 16..26
H13 = clean | take(L20.H13, at=last, from=Cty)
