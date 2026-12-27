"""Conservative, local quantity comparisons. A warning is never a verdict."""
import re
from decimal import Decimal

UNITS = {
    "mg": ("mass", ".001"), "g": ("mass", "1"), "kg": ("mass", "1000"),
    "ms": ("time", ".001"), "seconds": ("time", "1"), "s": ("time", "1"),
    "minutes": ("time", "60"), "hours": ("time", "3600"),
    "%": ("percent", "1"), "percent": ("percent", "1"),
    "percentage points": ("points", "1"), "pp": ("points", "1"),
    "gpus": ("gpu", "1"), "layers": ("layer", "1"), "participants": ("people", "1"),
    "patients": ("people", "1"), "samples": ("samples", "1"),
    "parameters": ("parameters", "1"),
}
NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
QUANTITY = re.compile(
    rf"(?<![\w.])(?P<op>>=|<=|>|<|≥|≤|more than|less than|at least|at most)?\s*"
    rf"(?P<num>{NUM})\s*(?:(?P<scale>million|billion)\s+)?"
    rf"(?:(?:NVIDIA\s+(?:P100\s+)?|identical\s+))?(?P<unit>{'|'.join(UNITS)})(?![\w/])", re.I)
CHANGE = re.compile(rf"\bfrom\s+({NUM})\s*%\s+to\s+({NUM})\s*%", re.I)


def number(value):
    return Decimal(value.replace(",", ""))


def quantities(text):
    for m in QUANTITY.finditer(text):
        kind, factor = UNITS[m["unit"].lower()]
        scale = {None: 1, "million": 10**6, "billion": 10**9}[(m["scale"] or "").lower() or None]
        yield kind, number(m["num"]) * Decimal(factor) * scale, (m["op"] or "").lower(), m[0].strip()


def compatible(value, op, target):
    if op in (">", "more than"):
        return value > target
    if op in ("<", "less than"):
        return value < target
    if op in (">=", "≥", "at least"):
        return value >= target
    if op in ("<=", "≤", "at most"):
        return value <= target
    return value == target


def warnings(claim, passage):
    observed = list(quantities(passage))
    changes = [(number(a), number(b)) for a, b in CHANGE.findall(passage)]
    flags = []
    for kind, target, op, label in quantities(claim):
        values = [v for k, v, comparison, _ in observed if k == kind and not comparison]
        if changes and kind in ("points", "percent") and re.search(
                r"\bby\s+" + re.escape(label), claim, re.I):
            values = [abs(b-a) for a, b in changes] if kind == "points" else [
                abs(b-a)*100/abs(a) for a, b in changes if a]
        if not values:
            flags.append(f"No comparable quantity for {label}")
        elif not any(compatible(v, op, target) for v in values):
            flags.append(f"Check value or bound for {label}")
    return flags
