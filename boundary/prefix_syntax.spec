# Is "word" a cue for the mention, or generic previous-token dependence? gap = bias(:a0) - bias(:a1).
task light@word:*, light@the:*, light@bare:*, light@colon:*, light@term:*, light@box:*, light@far:*, light@ignore:*, hard@word:*, hard@the:*, hard@bare:*, hard@colon:*, hard@term:*, hard@box:*, hard@far:*, hard@ignore:*
report C
Prev  = clean | erase0(L0.V*, at=a0-1+a1-1)
Word  = clean | erase0(L0.V*, at=tok:word)
Ment  = clean | erase0(L0.V*, at=a0+a1)
First = clean | erase0(L0.V*, at=0)
