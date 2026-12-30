# Claude round: mention state at resid[16] moved along the same Ignore->Note path t in both contexts. Prereg in hi.txt.
# In pnote: take(..., from=clean@pignore, k) puts the mention at t = 1-k.
task light@pnote:*, hard@pnote:*
report C
Gm025 = clean | take(resid[16], at=4, from=clean@pignore, k=-0.25)
G0 = clean | take(resid[16], at=4, from=clean@pignore, k=0)
G025 = clean | take(resid[16], at=4, from=clean@pignore, k=0.25)
G05 = clean | take(resid[16], at=4, from=clean@pignore, k=0.5)
G075 = clean | take(resid[16], at=4, from=clean@pignore, k=0.75)
G1 = clean | take(resid[16], at=4, from=clean@pignore, k=1)
G125 = clean | take(resid[16], at=4, from=clean@pignore, k=1.25)
