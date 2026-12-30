# Which heads carry the operand's write to the last token, B20-23 (the post-B20 tail)?
task light, hard
report C
Word = clean | erase(L17.H12, at=op)
R{j}.{h} = clean | take(L{j}.H{h}, at=last, from=Word) for j in 20..23, h in 0..15
