task light@pignore:*, hard@pignore:*
report C
H{h} = clean | take(L13.H{h}, at=4, from=clean@pnote) for h in 0..15
All = clean | take(L13.attn, at=4, from=clean@pnote)
Earlier = clean | take(resid[12], at=4, from=clean@pnote)
Joint = Earlier | take(L13.attn, at=4, from=clean@pnote)

