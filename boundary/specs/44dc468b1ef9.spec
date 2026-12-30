task light@a0, light@a1, hard@a0, hard@a1
report C
M = clean | erase0(L0.V*, at=3)
Before = clean | erase0(L0.V*, at=2)
After = clean | erase0(L0.V*, at=4)
R{h} = M | take(L0.H{h}, at=3, from=clean) for h in 0..15
Gain10 = clean | scale(L0.V*, 0.1, at=3)
Gain25 = clean | scale(L0.V*, 0.25, at=3)
Gain50 = clean | scale(L0.V*, 0.5, at=3)
Gain75 = clean | scale(L0.V*, 0.75, at=3)
Gain90 = clean | scale(L0.V*, 0.9, at=3)
Gain110 = clean | scale(L0.V*, 1.1, at=3)
