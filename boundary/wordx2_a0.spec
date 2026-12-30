# Word transfer on new families (old, hot, rich): other word's Note-Ignore difference into Please-ignore (target a0). Prereg in hi.txt.
task old@pignore:a0, hot@pignore:a0, rich@pignore:a0
report C
L20Own = clean | take(resid[20], at=last, from=clean@pnote)
L20X = clean | take(resid[20], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
M16Own = clean | take(resid[16], at=4, from=clean@pnote)
M16X = clean | take(resid[16], at=4, from=clean@pnote:a1, base=clean@pignore:a1)
L16Own = clean | take(resid[16], at=last, from=clean@pnote)
L16X = clean | take(resid[16], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
