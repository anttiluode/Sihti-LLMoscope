task light@a0, light@a1, light@ignore:*, hard@a0, hard@a1, hard@ignore:*
report C
M17 = clean | erase0(L17.V*, at=a0+a1)
Last17 = clean | take(L17.attn, at=last, from=M17)
Rest17 = clean | take(L17.attn, at=~last, from=M17)
M25 = clean | erase0(L25.V*, at=a0+a1)
Last25 = clean | take(L25.attn, at=last, from=M25)
Rest25 = clean | take(L25.attn, at=~last, from=M25)
H{h} = clean | take(L25.H{h}, at=last, from=M25) for h in 0..15
