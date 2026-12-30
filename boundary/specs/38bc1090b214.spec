task hard, light
report C
Word = clean | erase(L17.H12, at=op)
W20 = Word | take(L20.H6, L20.H12, at=last, from=clean)
All20 = Word | take(L20.attn, at=last, from=clean)
All21 = W20 | take(L21.attn, at=last, from=clean)
Both = Word | take(L20.attn, L21.attn, at=last, from=clean)
Drop{h} = W20 | take(L21.H{h}, at=last, from=clean) for h in 0..15
VWord = clean | take(L22.V7, at=last, from=Word)
OutWord = clean | take(L22.H15, at=last, from=VWord)
VW20 = clean | take(L22.V7, at=last, from=W20)
OutW20 = clean | take(L22.H15, at=last, from=VW20)
VAll20 = clean | take(L22.V7, at=last, from=All20)
OutAll20 = clean | take(L22.H15, at=last, from=VAll20)
VAll21 = clean | take(L22.V7, at=last, from=All21)
OutAll21 = clean | take(L22.H15, at=last, from=VAll21)
VBoth = clean | take(L22.V7, at=last, from=Both)
OutBoth = clean | take(L22.H15, at=last, from=VBoth)
VDrop{h} = clean | take(L22.V7, at=last, from=Drop{h}) for h in 0..15
OutDrop{h} = clean | take(L22.H15, at=last, from=VDrop{h}) for h in 0..15

