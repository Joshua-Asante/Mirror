"""Detect MMLU items whose options refer to other options by position or letter
("both b and c", "all of the above", "A and B"). Rotating their options changes what they mean,
so exp2 excludes them (addendum 4)."""
from __future__ import annotations

import re

_LETTER_COMBO = re.compile(r"(?<![\w'’])\(?([a-d])\)?\s*(?:,|and|&|or|nor|\+)\s*\(?([a-d])\)?(?![\w'’])", re.I)
_ABOVE = re.compile(r"\b(?:all|none|both|neither|either|any)\b[^.]{0,20}\b(?:above|below|following|these|those|preceding|previous)\b", re.I)
_BARE_ABOVE = re.compile(r"^\s*(?:the\s+)?(?:above|both|all|none|neither)\s*\.?\s*$", re.I)
_OPTION_REF = re.compile(r"\b(?:options?|choices?|answers?)\s*\(?[a-d]\)?(?![\w])", re.I)


# Matched by the patterns above but checked by hand and found NOT to refer to other options
# (the letters name propositions in the question). Keyed by exp2 item id.
NOT_POSITION_DEPENDENT = {
    "721579e9449e5b47",  # "Consistent. Consistent valuation when A and D are true ..." (propositions A-D)
}


def is_position_dependent(options, item_id: str | None = None) -> bool:
    if item_id is not None and item_id in NOT_POSITION_DEPENDENT:
        return False
    for o in options:
        o = str(o)
        if _LETTER_COMBO.search(o) or _ABOVE.search(o) or _BARE_ABOVE.search(o) or _OPTION_REF.search(o):
            return True
    return False
