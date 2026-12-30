# Claude round: strict boundary decomposition of block 17's binding (Astra's note). Target a1, donor a0. ASCII only. Prereg in hi.txt.
task light@pignore:a1, hard@pignore:a1
report C
Own17 = clean | take(resid[17], at=last, from=clean@pnote)
X17 = clean | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XFr = clean | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XmA = clean | take(L17.H*, at=last, from=clean@pignore:a0, base=clean@pnote:a0) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XmH13 = clean | take(L17.H13, at=last, from=clean@pignore:a0, base=clean@pnote:a0) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XmH1 = clean | take(L17.H1, at=last, from=clean@pignore:a0, base=clean@pnote:a0) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XmH12 = clean | take(L17.H12, at=last, from=clean@pignore:a0, base=clean@pnote:a0) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
XmH0 = clean | take(L17.H0, at=last, from=clean@pignore:a0, base=clean@pnote:a0) | take(L17.mlp, at=last, from=clean) | take(resid[17], at=last, from=clean@pnote:a0, base=clean@pignore:a0)
B0 = clean | take(resid[16], at=last, from=clean@pnote:a0, base=clean@pignore:a0) | take(L17.H*, at=last, from=clean) | take(L17.mlp, at=last, from=clean)
