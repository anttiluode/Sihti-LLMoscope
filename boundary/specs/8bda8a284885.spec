# Claude round: own last-token switch of the indirect pair (hint -> noise base). Prereg in hi.txt.
task light@noise:*, hard@noise:*, light@hint:*, hard@hint:*
report C
OwnLast = clean | take(resid[20], at=last, from=clean@hint)
