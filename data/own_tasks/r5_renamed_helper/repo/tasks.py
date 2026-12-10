"""Task list. Usage: python tasks.py"""
from datetime import date

from dates import parse_date

TASKS = [
    ("Submit poster", "2026-12-02"),
    ("Final presentation", "2026-12-08"),
    ("Final report", "2026-12-12"),
]


def main(today=None):
    today = today or date.today()
    for title, due in TASKS:
        print(f"{title}: due {parse_date(due)}")


if __name__ == "__main__":
    main()
