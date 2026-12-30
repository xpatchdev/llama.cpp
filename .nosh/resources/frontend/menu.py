"""Terminal controls shared by the AI interfaces."""

import os
import sys


def accent(text):
    if sys.stdout.isatty() and os.getenv("TERM") != "dumb" and "NO_COLOR" not in os.environ:
        return f"\033[1;36m{text}\033[0m"
    return text


def heading(section=""):
    suffix = f" / {section}" if section else ""
    print("\n  " + accent("NOSH / AI") + suffix + "\n")


def choose(options, prompt):
    for key, label in options.items():
        print(f"  {accent('[' + key + ']')} {label}")
    while True:
        value = input(f"\n  {prompt} > ").strip().upper()
        if value in options:
            return value
        print("  Choose a listed option.")
