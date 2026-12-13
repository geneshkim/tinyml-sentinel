"""Sales report. Usage: python report.py"""
import csv


def load(path="sales.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = load()
    print(f"{len(rows)} sales")
    # TODO: print the total of the amount column


if __name__ == "__main__":
    main()
