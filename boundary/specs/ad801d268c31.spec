# L25H14/H15 under Ignore: routing (Q_h + K7 from Word) vs values (V7 from Word) vs whole head. Gap = bias(:a0)-bias(:a1).
task light@ignore:*, hard@ignore:*
report C
Self   = clean | take(L25.H14, at=last, from=clean@ignore)          # identity: own style must equal clean
Full14 = clean | take(L25.H14, at=last, from=clean@word)
Full15 = clean | take(L25.H15, at=last, from=clean@word)
Both   = clean | take(L25.H14, L25.H15, at=last, from=clean@word)
X14    = clean | take(L25.Q14, at=last, from=clean@word) | take(L25.K7, from=clean@word)
X15    = clean | take(L25.Q15, at=last, from=clean@word) | take(L25.K7, from=clean@word)
XV     = clean | take(L25.V7, from=clean@word)
Route14 = clean | take(L25.H14, at=last, from=X14)
Route15 = clean | take(L25.H15, at=last, from=X15)
Value14 = clean | take(L25.H14, at=last, from=XV)
Value15 = clean | take(L25.H15, at=last, from=XV)
