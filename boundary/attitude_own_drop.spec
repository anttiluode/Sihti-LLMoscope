# Claude round: own last-token switch of the synonym pair (keep -> drop base). Prereg in hi.txt.
task light@pdrop:*, hard@pdrop:*, light@pkeep:*, hard@pkeep:*
report C
OwnLast = clean | take(resid[20], at=last, from=clean@pkeep)
