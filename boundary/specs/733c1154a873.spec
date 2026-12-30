task light, hard
report C
Word = clean | erase(L17.H12, at=op)
Head = clean | take(L22.H15, at=last, from=Word)
Sibling = clean | take(L22.H14, at=last, from=Word)
Query = clean | take(L22.Q15, from=Word)
OnlyQuery = clean | take(L22.H15, at=last, from=Query)
Key = clean | take(L22.K7, from=Word)
OnlyKey = clean | take(L22.H15, at=last, from=Key)
Value = clean | take(L22.V7, from=Word)
OnlyValue = clean | take(L22.H15, at=last, from=Value)
OperandK = clean | take(L22.K7, at=op, from=Word)
OnlyOperandK = clean | take(L22.H15, at=last, from=OperandK)
OperandV = clean | take(L22.V7, at=op, from=Word)
OnlyOperandV = clean | take(L22.H15, at=last, from=OperandV)
OutsideV = clean | take(L22.V7, at=~op, from=Word)
OnlyOutsideV = clean | take(L22.H15, at=last, from=OutsideV)
Full = clean | take(L22.Q15, L22.K7, L22.V7, from=Word)
OnlyFull = clean | take(L22.H15, at=last, from=Full)
OperandKV = clean | take(L22.K7, L22.V7, at=op, from=Word)
OnlyOperandKV = clean | take(L22.H15, at=last, from=OperandKV)

