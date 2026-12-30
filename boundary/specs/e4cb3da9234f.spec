task light@pignore:*, hard@pignore:*
report C
Earlier = clean | take(resid[12], at=4, from=clean@pnote)
Fixed = Earlier | take(L13.attn, at=4, from=clean)
Carry = clean | take(resid[13], at=4, from=Fixed)
Joint = Earlier | take(L13.attn, at=4, from=clean@pnote)
Check = clean | take(resid[13], at=4, from=Joint)
Ten = clean | take(L13.H10, at=4, from=clean@pnote)
Rest = clean | take(L13.H0, L13.H1, L13.H2, L13.H3, L13.H4, L13.H5, L13.H6, L13.H7, L13.H8, L13.H9, L13.H11, L13.H12, L13.H13, L13.H14, L13.H15, at=4, from=clean@pnote)
KTen = clean | take(L25.K7, at=4, from=Ten)
ViaTen = clean | take(L25.H14, at=last, from=KTen)
KRest = clean | take(L25.K7, at=4, from=Rest)
ViaRest = clean | take(L25.H14, at=last, from=KRest)
KCarry = clean | take(L25.K7, at=4, from=Carry)
ViaCarry = clean | take(L25.H14, at=last, from=KCarry)

