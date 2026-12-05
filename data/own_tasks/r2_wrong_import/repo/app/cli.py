"""python -m app.cli "Some Title" prints a URL slug."""
import sys

from app.util.text import slugify   # module was moved to app/utils/ last week


def main(argv):
    if len(argv) < 2:
        print('usage: python -m app.cli "<title>"')
        return 2
    print(slugify(argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
