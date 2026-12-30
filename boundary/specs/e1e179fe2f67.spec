task light@word:*, hard@word:*
report C
B{j} = clean | take(L{j}.attn, at=last, from=clean@ignore) for j in 0..27
Q = clean | take(L25.Q14, at=last, from=clean@ignore)
K = clean | take(L25.K7, from=clean@ignore)
KM = clean | take(L25.K7, at=3, from=clean@ignore)
KO = clean | take(L25.K7, at=~3, from=clean@ignore)
QK = Q | take(L25.K7, from=clean@ignore)
Full = clean | take(L25.H14, at=last, from=clean@ignore)
OnlyK = clean | take(L25.H14, at=last, from=K)
OnlyKM = clean | take(L25.H14, at=last, from=KM)
OnlyKO = clean | take(L25.H14, at=last, from=KO)
Route = clean | take(L25.H14, at=last, from=QK)

