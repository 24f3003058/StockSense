"""Owner-facing number formatting (Indian digit grouping)."""

from __future__ import annotations

import math


def indian_group(n: int) -> str:
    """Group digits the Indian way: 1234567 -> '12,34,567'."""
    s = str(abs(int(n)))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-" if n < 0 else "") + s


def inr(value: float, decimals: int = 0) -> str:
    """Rupee amount for display, e.g. 128500 -> 'Rs 1,28,500'."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "Rs -"
    scale = 10**decimals
    units = math.floor(abs(float(value)) * scale + 0.5)  # round half up, like a till
    whole, frac = divmod(units, scale)
    text = indian_group(whole)
    if decimals:
        text += f".{frac:0{decimals}d}"
    return f"{'-' if value < 0 and units else ''}Rs {text}"
