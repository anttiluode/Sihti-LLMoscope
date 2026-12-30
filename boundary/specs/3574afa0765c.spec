task light, hard
report C
Word = clean | erase(L17.H12, at=op)
Head = clean | take(L22.H15, at=last, from=Word)
Final = clean | take(L22.V7, at=last, from=Word)
H15Final = clean | take(L22.H15, at=last, from=Final)
H14Final = clean | take(L22.H14, at=last, from=Final)
Rest = clean | take(L22.V7, at=~op+last, from=Word)
H15Rest = clean | take(L22.H15, at=last, from=Rest)
H14Rest = clean | take(L22.H14, at=last, from=Rest)
Operand = clean | take(L22.V7, at=op, from=Word)
H15Operand = clean | take(L22.H15, at=last, from=Operand)
H14Operand = clean | take(L22.H14, at=last, from=Operand)

