"""Balanced order for both variants of the fixed-quota experiment."""
def runs(names,rounds):
    if (names,rounds)!=("AB",4):
        raise ValueError("only four pairs over A and B")
    for rep in range(1,5):
        for w in names:
            first_static=(rep in (1,4))==(w=="A")
            for plus in ((0,4) if first_static else (4,0)):
                yield (w,rep+plus,"quota")
