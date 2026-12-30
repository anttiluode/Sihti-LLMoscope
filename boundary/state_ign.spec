# Pooled state test: push k x (pnote - pignore) on L25H14 at last in pignore context; MLP 25-27 response. Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
Pm2 = clean | take(L25.H14, at=last, from=clean@pnote, k=-2)
Mm2 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Pm2)
Pm1 = clean | take(L25.H14, at=last, from=clean@pnote, k=-1)
Mm1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Pm1)
Pm0p5 = clean | take(L25.H14, at=last, from=clean@pnote, k=-0.5)
Mm0p5 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Pm0p5)
P0p5 = clean | take(L25.H14, at=last, from=clean@pnote, k=0.5)
M0p5 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P0p5)
P1 = clean | take(L25.H14, at=last, from=clean@pnote, k=1)
M1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P1)
P2 = clean | take(L25.H14, at=last, from=clean@pnote, k=2)
M2 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P2)
P3 = clean | take(L25.H14, at=last, from=clean@pnote, k=3)
M3 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P3)
