"""Console settings shared by the command-line entry points."""
import sys


def utf8_output() -> None:
    # Redirected Windows streams may use a code page that cannot print the
    # selected directory or prompt. Do not change streams on module import.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() != "utf-8":
            stream.reconfigure(encoding="utf-8")
