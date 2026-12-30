# L22H7 against the Note/Ignore switch: routing (Q7 at last + K3) vs values (V3), nested to change only H7. Into word from ignore.
task light@word:*, hard@word:*
report C
Full  = clean | take(L22.H7, at=last, from=clean@ignore)
XR    = clean | take(L22.Q7, at=last, from=clean@ignore) | take(L22.K3, from=clean@ignore)
XQ    = clean | take(L22.Q7, at=last, from=clean@ignore)
XKm   = clean | take(L22.K3, at=a0+a1, from=clean@ignore)
XV    = clean | take(L22.V3, from=clean@ignore)
XVm   = clean | take(L22.V3, at=a0+a1, from=clean@ignore)
Route = clean | take(L22.H7, at=last, from=XR)
Query = clean | take(L22.H7, at=last, from=XQ)
KeyM  = clean | take(L22.H7, at=last, from=XKm)
Value = clean | take(L22.H7, at=last, from=XV)
ValM  = clean | take(L22.H7, at=last, from=XVm)
