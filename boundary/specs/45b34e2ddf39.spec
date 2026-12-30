# Claude round: mention state at resid[16] moved along the same Ignore->Note path t in both contexts. Prereg in hi.txt.
# In pignore: take(..., from=clean@pnote, k) puts the mention at t = k.
task light@pignore:*, hard@pignore:*
report C
Gm025 = clean | take(resid[16], at=4, from=clean@pnote, k=-0.25)
G0 = clean | take(resid[16], at=4, from=clean@pnote, k=0)
G025 = clean | take(resid[16], at=4, from=clean@pnote, k=0.25)
G05 = clean | take(resid[16], at=4, from=clean@pnote, k=0.5)
G075 = clean | take(resid[16], at=4, from=clean@pnote, k=0.75)
G1 = clean | take(resid[16], at=4, from=clean@pnote, k=1)
G125 = clean | take(resid[16], at=4, from=clean@pnote, k=1.25)
