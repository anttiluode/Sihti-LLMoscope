# Does L22H15's read of the last token's value (36% of its effect) come through L20H6/H12?
task light, hard
report C
Word     = clean | erase(L17.H12, at=op)
Final    = clean | take(L22.V7, at=last, from=Word)
H15Final = clean | take(L22.H15, at=last, from=Final)
# clamp: Word with L20H6/H12 at last held clean -> what is left of H15's last-value read
W20      = Word | take(L20.H6, L20.H12, at=last, from=clean)
FinalW20 = clean | take(L22.V7, at=last, from=W20)
H15W20   = clean | take(L22.H15, at=last, from=FinalW20)
# clamp all attention at last in B20-21 (adds L21H4 and the rest)
W2021    = Word | take(L20.attn, L21.attn, at=last, from=clean)
FinalW2021 = clean | take(L22.V7, at=last, from=W2021)
H15W2021 = clean | take(L22.H15, at=last, from=FinalW2021)
# converse: only L20H6/H12 at last changed as in Word
V20      = clean | take(L20.H6, L20.H12, at=last, from=Word)
FinalV20 = clean | take(L22.V7, at=last, from=V20)
H15V20   = clean | take(L22.H15, at=last, from=FinalV20)
