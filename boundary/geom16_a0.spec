# Claude round: Astra's geometry. Other-word Note-Ignore difference at resid[16] on matched position sets; receiver head scan; H13 Q vs K/V. Target a0. ASCII. Prereg in hi.txt.
task light@pignore:a0, hard@pignore:a0
report C
Own_last = clean | take(resid[16], at=last, from=clean@pnote)
X_last = clean | take(resid[16], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
Xf13_last = clean | take(resid[16], at=last, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H13, at=last, from=clean)
Of13_last = clean | take(resid[16], at=last, from=clean@pnote) | take(L17.H13, at=last, from=clean)
Own_ment = clean | take(resid[16], at=4, from=clean@pnote)
X_ment = clean | take(resid[16], at=4, from=clean@pnote:a1, base=clean@pignore:a1)
Xf13_ment = clean | take(resid[16], at=4, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H13, at=last, from=clean)
Of13_ment = clean | take(resid[16], at=4, from=clean@pnote) | take(L17.H13, at=last, from=clean)
Own_pre = clean | take(resid[16], at=~0+last, from=clean@pnote)
X_pre = clean | take(resid[16], at=~0+last, from=clean@pnote:a1, base=clean@pignore:a1)
Xf13_pre = clean | take(resid[16], at=~0+last, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H13, at=last, from=clean)
Of13_pre = clean | take(resid[16], at=~0+last, from=clean@pnote) | take(L17.H13, at=last, from=clean)
Own_all = clean | take(resid[16], at=~0, from=clean@pnote)
X_all = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1)
Xf13_all = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H13, at=last, from=clean)
Of13_all = clean | take(resid[16], at=~0, from=clean@pnote) | take(L17.H13, at=last, from=clean)
XQ13 = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.Q13, at=last, from=clean)
RKV = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.K6, L17.V6, from=clean)
XKV13 = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H13, at=last, from=RKV)
XfA = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H*, at=last, from=clean)
F{h} = clean | take(resid[16], at=~0, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H{h}, at=last, from=clean) for h in 0..15
