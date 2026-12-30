# L22H7 against the Note/Ignore switch: routing (Q7 at last + K3) vs values (V3), nested to change only H7. Into ignore from word.
task light@ignore:*, hard@ignore:*
report C
Full  = clean | take(L22.H7, at=last, from=clean@word)
XR    = clean | take(L22.Q7, at=last, from=clean@word) | take(L22.K3, from=clean@word)
XQ    = clean | take(L22.Q7, at=last, from=clean@word)
XKm   = clean | take(L22.K3, at=a0+a1, from=clean@word)
XV    = clean | take(L22.V3, from=clean@word)
XVm   = clean | take(L22.V3, at=a0+a1, from=clean@word)
Route = clean | take(L22.H7, at=last, from=XR)
Query = clean | take(L22.H7, at=last, from=XQ)
KeyM  = clean | take(L22.H7, at=last, from=XKm)
Value = clean | take(L22.H7, at=last, from=XV)
ValM  = clean | take(L22.H7, at=last, from=XVm)
