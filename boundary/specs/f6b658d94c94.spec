task light, hard
Word = clean | erase(L17.H12, at=op)
End = clean | erase(L17.H12, at=last)
WordB{j} = clean | take(L{j}.attn, at=last, from=Word) for j in 18..27
WordR{j} = Word | take(L{j}.attn, at=last, from=clean) for j in 18..27
EndB{j} = clean | take(L{j}.attn, at=last, from=End) for j in 18..27
EndR{j} = End | take(L{j}.attn, at=last, from=clean) for j in 18..27

