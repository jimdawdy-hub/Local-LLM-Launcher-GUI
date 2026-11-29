"""Redact engine output independently of the GUI's lifetime."""
import json
import subprocess
import sys

from .credentials import redact


def main():
    command = json.load(sys.stdin)
    try:
        engine = subprocess.Popen(command["argv"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
    except (OSError, ValueError):
        print("[launcher] could not start the inference executable", file=sys.stderr)
        return 1
    with engine.stdout:
        for line in engine.stdout:
            sys.stdout.buffer.write(redact(line, command["secrets"]))
            sys.stdout.buffer.flush()
    return engine.wait()


if __name__ == "__main__":
    raise SystemExit(main())
