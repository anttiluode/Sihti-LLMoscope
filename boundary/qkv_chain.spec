# Which projection carries L20H6/H12's part of the L17H12 chain? Group K3/V3 also feeds H7; K6/V6 also feeds H13.
task light, hard
report C, kl
TE   = clean | erase(L17.H12)
H    = clean | take(L20.H6, L20.H12, from=TE)
Hgrp = clean | take(L20.H6, L20.H7, L20.H12, L20.H13, from=TE)
Q    = clean | take(L20.Q6, L20.Q12, from=TE)
K    = clean | take(L20.K3, L20.K6, from=TE)
V    = clean | take(L20.V3, L20.V6, from=TE)
Kop  = clean | take(L20.K3, L20.K6, from=TE, at=op)
Vop  = clean | take(L20.V3, L20.V6, from=TE, at=op)
# withheld branch: does restoring block-20 projections from clean rescue it?
W    = clean | erase(resid[5], at=suffix)
WQ   = W | take(L20.Q*, from=clean)
WK   = W | take(L20.K*, from=clean)
WV   = W | take(L20.V*, from=clean)
WV36 = W | take(L20.V3, L20.V6, from=clean)
WVop = W | take(L20.V3, L20.V6, from=clean, at=op)
