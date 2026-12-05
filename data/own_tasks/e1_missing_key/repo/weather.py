"""Tiny weather CLI."""
import sys


def get_temperature_f(city):
    """Return the current temperature in Fahrenheit for `city`."""
    raise NotImplementedError("not wired up to the API yet")


def main(argv):
    if len(argv) != 2:
        print("usage: python weather.py <city>")
        return 2
    print(f"{argv[1]}: {get_temperature_f(argv[1]):.0f}°F")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
