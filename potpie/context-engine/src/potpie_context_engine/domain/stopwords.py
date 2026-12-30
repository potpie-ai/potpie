"""Closed-class words that carry no topic.

Search terms and match checks leave these out. Words a user might plausibly
search for ("no", "not", "off", "all") are not here: an operator searching
"not cumulative" means it.
"""

from __future__ import annotations

FILLER_WORDS = frozenset(
    """
    a an the this that these those
    i we you he she it they them us me my our your its their
    is am are was were be been being do does did doing done
    have has had having will would shall should can could may might must
    of in on at to from by for with without into onto over under about as
    and or but if then than so because while during before after
    what when where which who whom whose why how
    there here any some each every
    """.split()
)

__all__ = ["FILLER_WORDS"]
