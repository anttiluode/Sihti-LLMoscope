task light, hard
report C
Word = clean | erase(L17.H12, at=op)
OpV = clean | take(L22.V7, at=op, from=Word)
LastV = clean | take(L22.V7, at=last, from=Word)
AllV = clean | take(L22.V7, from=Word)
BothWord = clean | take(L22.H14, L22.H15, at=last, from=Word)
BothOpV = clean | take(L22.H14, L22.H15, at=last, from=OpV)
BothLastV = clean | take(L22.H14, L22.H15, at=last, from=LastV)
BothAllV = clean | take(L22.H14, L22.H15, at=last, from=AllV)
Back = Word | take(L22.H14, L22.H15, at=last, from=clean)
BackLast = Word | take(L22.V7, at=last, from=clean)

