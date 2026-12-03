"""Command line: `binade pack ...`, `binade unpack ...` and `binade serve ...`."""

import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("pack", "unpack", "serve"):
        sys.exit("usage: binade {pack,unpack,serve} ...  (binade pack --help for options)")
    cmd = sys.argv.pop(1)
    sys.argv[0] = f"binade {cmd}"
    if cmd == "pack":
        from .pack import main as run
    elif cmd == "serve":
        from .mlx.serve import main as run
    else:
        from .unpack import main as run
    run()


if __name__ == "__main__":
    main()
