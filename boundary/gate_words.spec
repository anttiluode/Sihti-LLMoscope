# Validation gate for word families (nolog).
task old@pnote:*, old@pignore:*, hot@pnote:*, hot@pignore:*, right@pnote:*, right@pignore:*, rich@pnote:*, rich@pignore:*, light@pnote:*, light@pignore:*
report C
Id = clean | scale(L0.attn, 1, at=0)
