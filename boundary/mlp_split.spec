# MLP response by MLP block range (17–21 / 22–24 / 25–27) to pushes entering at last at B17, B22, B25 (H14), and L13H10. Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
Ten = clean | take(L13.H10, at=4, from=clean@pnote)
P17 = clean | take(L17.attn, at=last, from=clean@pnote)
P22 = clean | take(L22.attn, at=last, from=clean@pnote)
P14 = clean | take(L25.H14, at=last, from=clean@pnote)
Ten_a = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, at=last, from=Ten)
Ten_b = clean | take(L22.mlp, L23.mlp, L24.mlp, at=last, from=Ten)
Ten_c = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=Ten)
P17_a = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, at=last, from=P17)
P17_b = clean | take(L22.mlp, L23.mlp, L24.mlp, at=last, from=P17)
P17_c = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P17)
P22_a = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, at=last, from=P22)
P22_b = clean | take(L22.mlp, L23.mlp, L24.mlp, at=last, from=P22)
P22_c = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P22)
P14_a = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, at=last, from=P14)
P14_b = clean | take(L22.mlp, L23.mlp, L24.mlp, at=last, from=P14)
P14_c = clean | take(L25.mlp, L26.mlp, L27.mlp, at=last, from=P14)
