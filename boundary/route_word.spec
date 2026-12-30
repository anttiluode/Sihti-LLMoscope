# L25H14/H15 under Word: routing (Q_h + K7 from Ignore) vs values (V7 from Ignore) vs whole head. Gap = bias(:a0)-bias(:a1).
task light@word:*, hard@word:*
report C
Self   = clean | take(L25.H14, at=last, from=clean@word)          # identity: own style must equal clean
Full14 = clean | take(L25.H14, at=last, from=clean@ignore)
Full15 = clean | take(L25.H15, at=last, from=clean@ignore)
Both   = clean | take(L25.H14, L25.H15, at=last, from=clean@ignore)
X14    = clean | take(L25.Q14, at=last, from=clean@ignore) | take(L25.K7, from=clean@ignore)
X15    = clean | take(L25.Q15, at=last, from=clean@ignore) | take(L25.K7, from=clean@ignore)
XV     = clean | take(L25.V7, from=clean@ignore)
Route14 = clean | take(L25.H14, at=last, from=X14)
Route15 = clean | take(L25.H15, at=last, from=X15)
Value14 = clean | take(L25.H14, at=last, from=XV)
Value15 = clean | take(L25.H15, at=last, from=XV)
