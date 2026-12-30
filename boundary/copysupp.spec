# Copy suppression test for L22H14 (vs H15): answer-token mentions in a neutral prefix.
# Read bias = (m0+m1)/2 shift (toward answer0) when a head is zeroed at last, or cut off from the mention.
task light@*, hard@*
report C
Z14   = clean | erase0(L22.H14, at=last)
Z15   = clean | erase0(L22.H15, at=last)
Mute0 = clean | erase0(L22.V7, at=a0)
Mute1 = clean | erase0(L22.V7, at=a1)
N14_0 = clean | take(L22.H14, at=last, from=Mute0)
N14_1 = clean | take(L22.H14, at=last, from=Mute1)
N15_0 = clean | take(L22.H15, at=last, from=Mute0)
N15_1 = clean | take(L22.H15, at=last, from=Mute1)
