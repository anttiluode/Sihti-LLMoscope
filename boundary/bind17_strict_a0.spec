# Claude round: strict boundary decomposition of block 17's binding (Astra's note). Target a0, donor a1. ASCII only. Prereg in hi.txt.
task light@pignore:a0, hard@pignore:a0
report C
Own17 = clean | take(resid[17], at=last, from=clean@pnote)
X17 = clean | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XFr = clean | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XmA = clean | take(L17.H*, at=last, from=clean@pignore:a1, base=clean@pnote:a1) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XmH13 = clean | take(L17.H13, at=last, from=clean@pignore:a1, base=clean@pnote:a1) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XmH1 = clean | take(L17.H1, at=last, from=clean@pignore:a1, base=clean@pnote:a1) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XmH12 = clean | take(L17.H12, at=last, from=clean@pignore:a1, base=clean@pnote:a1) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
XmH0 = clean | take(L17.H0, at=last, from=clean@pignore:a1, base=clean@pnote:a1) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a1, base=clean@pignore:a1)
B0 = clean | take(resid[16], at=last, from=clean@pnote:a1, base=clean@pignore:a1) | take(L17.H*, at=last, from=clean) | take(L17.mlp, at=last, from=clean)
