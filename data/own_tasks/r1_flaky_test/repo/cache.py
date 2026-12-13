"""A tiny in-memory cache with a refresh step."""
import random
import time

_DATA = {}


def refresh():
    # Simulates a network round-trip of 10 to 90 ms.
    time.sleep(random.uniform(0.01, 0.09))
    _DATA["ready"] = True
