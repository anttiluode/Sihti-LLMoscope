# Observer round: does the late-MLP damping depend on the state (gap already high) or only on the push? Prereg in hi.txt.
# Note context; push delta = k' (Ignore - Note) on L25H14 at last. k'=-1 adds the same vector (Note - Ignore) as your pignore k=1.
task light@pnote:*, hard@pnote:*
report C
Nm2 = clean | take(L25.H14, at=last, from=clean@pignore, k=-2)
CNm2 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Nm2)
Nm1 = clean | take(L25.H14, at=last, from=clean@pignore, k=-1)
CNm1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Nm1)
N05 = clean | take(L25.H14, at=last, from=clean@pignore, k=0.5)
CN05 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=N05)
N1 = clean | take(L25.H14, at=last, from=clean@pignore, k=1)
CN1 = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=N1)
