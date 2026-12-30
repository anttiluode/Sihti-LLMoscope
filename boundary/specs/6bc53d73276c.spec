# Claude round: does the final token's state at resid[20] carry a shared "disposition" across wordings? Into pignore. Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
FromNote  = clean | take(resid[20], at=last, from=clean@pnote)
FromKeep  = clean | take(resid[20], at=last, from=clean@pkeep)
FromDrop  = clean | take(resid[20], at=last, from=clean@pdrop)
FromHint  = clean | take(resid[20], at=last, from=clean@hint)
FromNoise = clean | take(resid[20], at=last, from=clean@noise)
