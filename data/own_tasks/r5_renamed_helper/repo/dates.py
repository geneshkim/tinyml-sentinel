"""Date helpers."""
from datetime import date


def parse_iso_date(text):
    """'2026-12-24' -> date(2026, 12, 24). (Renamed from parse_date in the Nov cleanup.)"""
    y, m, d = (int(x) for x in text.split("-"))
    return date(y, m, d)
