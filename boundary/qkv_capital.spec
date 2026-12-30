# L20H13 on capital: query, key or value? K6/V6 is shared with H12.
task capital
report C, top1, kl
E13  = clean | erase(L20.H13)
EQ13 = clean | erase(L20.Q13)
EK6  = clean | erase(L20.K6)
EV6  = clean | erase(L20.V6)
EK6c = clean | erase(L20.K6, at=cue)
EV6c = clean | erase(L20.V6, at=cue)
EV6r = clean | erase(L20.V6, at=~cue)
