task light, hard
Word = clean | erase(L17.H12, at=op)
Source{j} = clean | take(resid[{j}], at=op, from=Word) for j in 17..26
Else{j} = clean | take(resid[{j}], at=~last, from=Word) for j in 17..26
Final{j} = clean | take(resid[{j}], at=last, from=Word) for j in 17..26

