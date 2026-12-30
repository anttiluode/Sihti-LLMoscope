# Observer round: where L13H10's instruction (Ten) reaches the answer. Into pignore from pnote. Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
Ten     = clean | take(L13.H10, at=4, from=clean@pnote)
KM7     = clean | take(L22.K3, at=4, from=clean@pnote)
Key7    = clean | take(L22.H7, at=last, from=KM7)
KTen7   = clean | take(L22.K3, at=4, from=Ten)
ViaTen7 = clean | take(L22.H7, at=last, from=KTen7)
KTen14  = clean | take(L25.K7, at=4, from=Ten)
ViaTen  = clean | take(L25.H14, at=last, from=KTen14)
ViaB17  = clean | take(L17.attn, at=last, from=Ten)
ViaB21  = clean | take(L21.attn, at=last, from=Ten)
ViaB22  = clean | take(L22.attn, at=last, from=Ten)
ViaB25  = clean | take(L25.attn, at=last, from=Ten)
