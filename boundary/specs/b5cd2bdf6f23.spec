task light@a0, light@a1, hard@a0, hard@a1
report C
M = clean | erase0(L0.V*, at=a0+a1)
Self = clean | take(L0.attn, at=a0+a1, from=M)
Others = clean | take(L0.attn, at=~a0+a1, from=M)
Final = clean | take(L0.attn, at=last, from=M)
H{h} = clean | take(L0.H{h}, at=a0+a1, from=M) for h in 0..15
Rescue3 = M | take(L0.H3, at=a0+a1, from=clean)

