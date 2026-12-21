"""Repair text that was UTF-8 encoded, then misread as Windows-1252 and encoded again (mojibake).

MovieLens tags.csv is valid UTF-8, but about 290 tags were already double- or triple-encoded upstream:
'AlmodÃ³var' -> 'Almodóvar' (TROUBLESHOOTING T30). The repair is applied only while it is lossless:
a string that does not round-trip is returned unchanged, so correct text is never altered.
"""


def repair_mojibake(s: str | None, max_rounds: int = 3) -> str | None:
    if s is None:
        return None
    for _ in range(max_rounds):
        try:
            r = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if r == s:
            break
        s = r
    return s
