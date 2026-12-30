# Observer round: direct-only push (late MLPs frozen) vs MLP-alone response, gap AND entropy. Prereg in hi.txt.
task light@pnote:*, hard@pnote:*
report C
Zero = clean | take(L25.H14, at=last, from=clean@pignore, k=0)
Pm2 = clean | take(L25.H14, at=last, from=clean@pignore, k=-2)
Mm2 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Pm2)
Dm2 = clean | take(L25.H14, at=last, from=clean@pignore, k=-2) | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=clean)
Pm1 = clean | take(L25.H14, at=last, from=clean@pignore, k=-1)
Mm1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Pm1)
Dm1 = clean | take(L25.H14, at=last, from=clean@pignore, k=-1) | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=clean)
P1 = clean | take(L25.H14, at=last, from=clean@pignore, k=1)
M1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P1)
D1 = clean | take(L25.H14, at=last, from=clean@pignore, k=1) | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=clean)
P2 = clean | take(L25.H14, at=last, from=clean@pignore, k=2)
M2 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P2)
D2 = clean | take(L25.H14, at=last, from=clean@pignore, k=2) | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=clean)
