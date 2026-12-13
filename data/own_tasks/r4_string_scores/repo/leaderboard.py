"""Leaderboard. Usage: python leaderboard.py"""
import sys


def load_scores(path="scores.txt"):
    """Returns a list of (name, score) pairs."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                name, score = line.split()
                pairs.append((name, score))
    return pairs


def main(argv):
    for name, score in load_scores():
        print(f"{name:>8} {score}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
