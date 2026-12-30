# Note/Ignore switch with the verb moved off token 0 ("Please note/ignore the word X."). Into pignore from pnote.
task light@pignore:*, hard@pignore:*
report C
Self    = clean | take(L25.H14, at=last, from=clean@pignore)
Full14  = clean | take(L25.H14, at=last, from=clean@pnote)
X14     = clean | take(L25.Q14, at=last, from=clean@pnote) | take(L25.K7, from=clean@pnote)
XQ14    = clean | take(L25.Q14, at=last, from=clean@pnote)
XK14    = clean | take(L25.K7, at=a0+a1, from=clean@pnote)
Route14 = clean | take(L25.H14, at=last, from=X14)
Query14 = clean | take(L25.H14, at=last, from=XQ14)
KeyM14  = clean | take(L25.H14, at=last, from=XK14)
Full7   = clean | take(L22.H7, at=last, from=clean@pnote)
B22     = clean | take(L22.attn, at=last, from=clean@pnote)
