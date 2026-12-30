# Word transfer: add the OTHER mentioned word's Note-Ignore difference into Please-ignore (target a1). Prereg in hi.txt.
task light@pignore:a1, hard@pignore:a1
report C
L20Own = clean | take(resid[20], at=last, from=clean@pnote)
L20OwnB = clean | take(resid[20], at=last, from=clean@pnote, base=clean@pignore)
L20X = clean | take(resid[20], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
M16Own = clean | take(resid[16], at=4, from=clean@pnote)
M16OwnB = clean | take(resid[16], at=4, from=clean@pnote, base=clean@pignore)
M16X = clean | take(resid[16], at=4, from=clean@pnote:a0, base=clean@pignore:a0)
L16Own = clean | take(resid[16], at=last, from=clean@pnote)
L16OwnB = clean | take(resid[16], at=last, from=clean@pnote, base=clean@pignore)
L16X = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
