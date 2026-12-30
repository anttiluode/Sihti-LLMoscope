# Where L13H10's instruction (Ten) is read: B25 and B22 per head at last, H14 query vs key, MLPs and attention at last as groups.
task light@pignore:*, hard@pignore:*
report C
Ten    = clean | take(L13.H10, at=4, from=clean@pnote)
A25.{h} = clean | take(L25.H{h}, at=last, from=Ten) for h in 0..15
A22.{h} = clean | take(L22.H{h}, at=last, from=Ten) for h in 0..15
QT14   = clean | take(L25.Q14, at=last, from=Ten)
Q14    = clean | take(L25.H14, at=last, from=QT14)
MLPs   = clean | take(L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=Ten)
Attns  = clean | take(L14.attn, L15.attn, L16.attn, L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, L25.attn, L26.attn, L27.attn, at=last, from=Ten)
Both   = clean | take(L14.attn, L15.attn, L16.attn, L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, L25.attn, L26.attn, L27.attn, L17.mlp, L18.mlp, L19.mlp, L20.mlp, L21.mlp, L22.mlp, L23.mlp, L24.mlp, L25.mlp, L26.mlp, L27.mlp, at=last, from=Ten)
