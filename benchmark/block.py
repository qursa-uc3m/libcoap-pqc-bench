"""Reproducible complete blocks, independent of shell loop and process order."""
import hashlib
import sys


def schedule(rows, seed, iteration):
    def rank(row):
        return hashlib.sha256(f"{seed}/{iteration}/{row}".encode()).digest()
    return sorted(rows, key=rank)


if __name__ == "__main__":
    sys.stdout.writelines(schedule(sys.stdin, *sys.argv[1:]))
