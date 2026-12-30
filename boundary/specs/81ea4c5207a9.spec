task light@ignore:*, hard@ignore:*
report C
B{j} = clean | take(L{j}.attn, at=last, from=clean@word) for j in 0..27
Q = clean | take(L25.Q14, at=last, from=clean@word)
K = clean | take(L25.K7, from=clean@word)
KM = clean | take(L25.K7, at=3, from=clean@word)
KO = clean | take(L25.K7, at=~3, from=clean@word)
QK = Q | take(L25.K7, from=clean@word)
Full = clean | take(L25.H14, at=last, from=clean@word)
OnlyK = clean | take(L25.H14, at=last, from=K)
OnlyKM = clean | take(L25.H14, at=last, from=KM)
OnlyKO = clean | take(L25.H14, at=last, from=KO)
Route = clean | take(L25.H14, at=last, from=QK)

