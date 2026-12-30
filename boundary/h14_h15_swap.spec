# H14 vs H15 opposition: attention (alpha) or output projection (W_O)? Both read the shared V7, so a head's
# o_proj-input slice is alpha_h . V; copy(H15 -> H14) gives H14 H15's attention and keeps H14's W_O.
# Effect of a V7 change = C(base) - C(base | take(head, from=base+dV)), read as rel(base) - rel(X).
task light, hard
report C
Self   = clean | copy(L22.H15, to=L22.H15, at=last)          # identity check: must equal clean
Word   = clean | erase(L17.H12, at=op)
# dV at last (Astra's Final) and at the operand
FL     = clean | take(L22.V7, at=last, from=Word)
FO     = clean | take(L22.V7, at=op, from=Word)
# alpha15 W15 / alpha14 W14 (the measured pair)
a15W15_L = clean | take(L22.H15, at=last, from=FL)
a14W14_L = clean | take(L22.H14, at=last, from=FL)
a15W15_O = clean | take(L22.H15, at=last, from=FO)
a14W14_O = clean | take(L22.H14, at=last, from=FO)
# alpha15 through W14: H14 gets H15's attention
B1     = clean | copy(L22.H15, to=L22.H14, at=last)
B1L    = B1 | take(L22.V7, at=last, from=Word)
B1O    = B1 | take(L22.V7, at=op, from=Word)
a15W14_L = B1 | take(L22.H14, at=last, from=B1L)
a15W14_O = B1 | take(L22.H14, at=last, from=B1O)
# alpha14 through W15: H15 gets H14's attention
B2     = clean | copy(L22.H14, to=L22.H15, at=last)
B2L    = B2 | take(L22.V7, at=last, from=Word)
B2O    = B2 | take(L22.V7, at=op, from=Word)
a14W15_L = B2 | take(L22.H15, at=last, from=B2L)
a14W15_O = B2 | take(L22.H15, at=last, from=B2O)
