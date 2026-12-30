# Observer round: are the late MLPs at last a brake on the instruction, or generic damping of any push? Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
Ten     = clean | take(L13.H10, at=4, from=clean@pnote)
MTen    = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=Ten)
Earl    = clean | take(resid[12], at=4, from=clean@pnote)
MEarl   = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=Earl)
P14     = clean | take(L25.H14, at=last, from=clean@pnote)
MP14    = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=P14)
P22     = clean | take(L22.attn, at=last, from=clean@pnote)
MP22    = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=P22)
P17     = clean | take(L17.attn, at=last, from=clean@pnote)
MP17    = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=P17)
Note    = clean | take(resid[16], at=all, from=clean@pnote)
MNote   = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=Note)
