"""
Container healthcheck script.

A standalone file instead of an inline Dockerfile command on purpose --
inline HEALTHCHECK commands with nested quotes (needed here to read the
PORT environment variable) are a common source of silent, hard-to-debug
Docker breakage, since Dockerfile shell-form directives and the shell's
own quote parsing interact in non-obvious ways. A real .py file avoids
that whole class of bug entirely.
"""
import os
import sys
import urllib.request

port = os.environ.get("PORT", "8000")
try:
    urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5)
    sys.exit(0)
except Exception:
    sys.exit(1)
