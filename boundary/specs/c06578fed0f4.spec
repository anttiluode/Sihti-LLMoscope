# Which receiver head applies the carried difference in block 17? X16 with block-17 parts frozen to the receiver's clean value at last. Target a1. Prereg in hi.txt.
task light@pignore:a1, hard@pignore:a1
report C
Own17 = clean | take(resid[17], at=last, from=clean@pnote)
X16 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
FrA = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.attn, at=last, from=clean)
Fr13 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H13, at=last, from=clean)
Fr1 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H1, at=last, from=clean)
Fr12 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H12, at=last, from=clean)
Fr0 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H0, at=last, from=clean)
Fr13_1 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H13, L17.H1, at=last, from=clean)
Self = clean | take(L17.H13, at=last, from=clean)
