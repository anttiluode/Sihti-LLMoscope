# Claude round: cross-family transfer matrix of the Note-Ignore difference on the mention at resid[16]. ASCII. Prereg in hi.txt.
task light@pignore:a0, light@pignore:a1, hard@pignore:a0, hard@pignore:a1, old@pignore:a0, old@pignore:a1, hot@pignore:a0, hot@pignore:a1, rich@pignore:a0, rich@pignore:a1
report C
Own = clean | take(resid[16], at=4, from=clean@pnote)
OwnB = clean | take(resid[16], at=4, from=clean@pnote, base=clean@pignore)
D_light_a0 = clean | take(resid[16], at=4, from=clean@/light/pnote:a0, base=clean@/light/pignore:a0)
D_light_a1 = clean | take(resid[16], at=4, from=clean@/light/pnote:a1, base=clean@/light/pignore:a1)
D_hard_a0 = clean | take(resid[16], at=4, from=clean@/hard/pnote:a0, base=clean@/hard/pignore:a0)
D_hard_a1 = clean | take(resid[16], at=4, from=clean@/hard/pnote:a1, base=clean@/hard/pignore:a1)
D_old_a0 = clean | take(resid[16], at=4, from=clean@/old/pnote:a0, base=clean@/old/pignore:a0)
D_old_a1 = clean | take(resid[16], at=4, from=clean@/old/pnote:a1, base=clean@/old/pignore:a1)
D_hot_a0 = clean | take(resid[16], at=4, from=clean@/hot/pnote:a0, base=clean@/hot/pignore:a0)
D_hot_a1 = clean | take(resid[16], at=4, from=clean@/hot/pnote:a1, base=clean@/hot/pignore:a1)
D_rich_a0 = clean | take(resid[16], at=4, from=clean@/rich/pnote:a0, base=clean@/rich/pignore:a0)
D_rich_a1 = clean | take(resid[16], at=4, from=clean@/rich/pnote:a1, base=clean@/rich/pignore:a1)
