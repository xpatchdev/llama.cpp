"""Entry point for interactive Nosh DEV sessions."""

import getpass
import os
import socket
import subprocess
import sys

from backends import llama_cpp, pytorch
from hardware import hardware
from menu import choose, heading


BACKENDS = (llama_cpp, pytorch)


def main():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        os.execv("/bin/bash", ["/bin/bash"])
    device = hardware()
    while True:
        try:
            heading()
            print(f"  {getpass.getuser()}@{socket.gethostname()}\n  {device}\n")
            choices = {}
            for i, backend in enumerate(BACKENDS, 1):
                status = backend.unavailable()
                if not status:
                    count = len(backend.models())
                    status = f"{count} model{'s' if count != 1 else ''}"
                choices[str(i)] = f"{backend.NAME:<15} {status}"
            choices.update(R="Refresh", S="Shell", Q="Quit")
            action = choose(choices, "Select interface")
            if action == "Q":
                return
            if action == "S":
                subprocess.run(["/bin/bash", "-i"])
            elif action != "R":
                backend = BACKENDS[int(action) - 1]
                if reason := backend.unavailable():
                    print(f"  {reason}")
                else:
                    backend.run()
        except KeyboardInterrupt:
            print()
        except EOFError:
            return
        except (OSError, subprocess.SubprocessError) as error:
            print(error, file=sys.stderr)
