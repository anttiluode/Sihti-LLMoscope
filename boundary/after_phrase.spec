# Where is the rest of the Note/Ignore switch after block j? Swap the frame after the period (6..last), last alone, frame without last, with/without mention. Prereg in hi.txt.
task light@pignore:*, hard@pignore:*
report C
Frame12 = clean | take(resid[12], at=~0+1+2+3+4+5, from=clean@pnote)
Last12 = clean | take(resid[12], at=last, from=clean@pnote)
Mid12 = clean | take(resid[12], at=~0+1+2+3+4+5+last, from=clean@pnote)
FrameM12 = clean | take(resid[12], at=~0+1+2+3+5, from=clean@pnote)
All12 = clean | take(resid[12], at=~0, from=clean@pnote)
Frame16 = clean | take(resid[16], at=~0+1+2+3+4+5, from=clean@pnote)
Last16 = clean | take(resid[16], at=last, from=clean@pnote)
Mid16 = clean | take(resid[16], at=~0+1+2+3+4+5+last, from=clean@pnote)
FrameM16 = clean | take(resid[16], at=~0+1+2+3+5, from=clean@pnote)
All16 = clean | take(resid[16], at=~0, from=clean@pnote)
Frame20 = clean | take(resid[20], at=~0+1+2+3+4+5, from=clean@pnote)
Last20 = clean | take(resid[20], at=last, from=clean@pnote)
Mid20 = clean | take(resid[20], at=~0+1+2+3+4+5+last, from=clean@pnote)
FrameM20 = clean | take(resid[20], at=~0+1+2+3+5, from=clean@pnote)
All20 = clean | take(resid[20], at=~0, from=clean@pnote)
