task light@ignore:*, hard@ignore:*
report C
Group1 = clean | take(L0.attn, L1.attn, L2.attn, L3.attn, L4.attn, L5.attn, L6.attn, L7.attn, L8.attn, L9.attn, L10.attn, L11.attn, L12.attn, L13.attn, L14.attn, L15.attn, L16.attn, at=last, from=clean@word)
Group2 = clean | take(L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, at=last, from=clean@word)
Group3 = clean | take(L0.attn, L1.attn, L2.attn, L3.attn, L4.attn, L5.attn, L6.attn, L7.attn, L8.attn, L9.attn, L10.attn, L11.attn, L12.attn, L13.attn, L14.attn, L15.attn, L16.attn, L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, at=last, from=clean@word)
Group4 = clean | take(L25.attn, L26.attn, L27.attn, at=last, from=clean@word)
Group5 = clean | take(L0.attn, L1.attn, L2.attn, L3.attn, L4.attn, L5.attn, L6.attn, L7.attn, L8.attn, L9.attn, L10.attn, L11.attn, L12.attn, L13.attn, L14.attn, L15.attn, L16.attn, L25.attn, L26.attn, L27.attn, at=last, from=clean@word)
Group6 = clean | take(L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, L25.attn, L26.attn, L27.attn, at=last, from=clean@word)
Group7 = clean | take(L0.attn, L1.attn, L2.attn, L3.attn, L4.attn, L5.attn, L6.attn, L7.attn, L8.attn, L9.attn, L10.attn, L11.attn, L12.attn, L13.attn, L14.attn, L15.attn, L16.attn, L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, L25.attn, L26.attn, L27.attn, at=last, from=clean@word)
Except14 = clean | take(L0.attn, L1.attn, L2.attn, L3.attn, L4.attn, L5.attn, L6.attn, L7.attn, L8.attn, L9.attn, L10.attn, L11.attn, L12.attn, L13.attn, L14.attn, L15.attn, L16.attn, L17.attn, L18.attn, L19.attn, L20.attn, L21.attn, L22.attn, L23.attn, L24.attn, L26.attn, L27.attn, at=last, from=clean@word) | take(L25.H0, L25.H1, L25.H2, L25.H3, L25.H4, L25.H5, L25.H6, L25.H7, L25.H8, L25.H9, L25.H10, L25.H11, L25.H12, L25.H13, L25.H15, at=last, from=clean@word)
Pair = clean | take(L17.attn, L21.attn, at=last, from=clean@word)
Trio = Pair | take(L25.H14, at=last, from=clean@word)
