# Word transfer on new families (old, hot, rich): other word's Note-Ignore difference into Please-ignore (target a1). Prereg in hi.txt.
task old@pignore:a1, hot@pignore:a1, rich@pignore:a1
report C
L20Own = clean | take(resid[20], at=last, from=clean@pnote)
L20X = clean | take(resid[20], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
M16Own = clean | take(resid[16], at=4, from=clean@pnote)
M16X = clean | take(resid[16], at=4, from=clean@pnote:a0, base=clean@pignore:a0)
L16Own = clean | take(resid[16], at=last, from=clean@pnote)
L16X = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
