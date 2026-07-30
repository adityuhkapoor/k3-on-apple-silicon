"""Wire contract for the warm inference server.

The server loads K3's resident weights once (~100-146 s, 55.5 GiB) and then
answers experiment requests over a Unix domain socket, so an experiment costs
seconds instead of a fresh process's full load.

Framing: one UTF-8 JSON object per line, newline terminated, both directions.

Every response uses the same envelope:

    {
      "ok": bool,
      "cmd": str,
      "run_index": int,          # monotonic per server process, from 1
      "config_run_count": int,   # times THIS exact config ran in this process
      "elapsed_ms": float,       # server-side handling time
      "result": {...} | None,
      "error": str | None,
    }

`run_index` and `config_run_count` exist because back-to-back runs in one
process are NOT directly comparable: the OS page cache warms between them.
Measured on this machine, a cold expert read takes 2.44 ms and a warm re-read
0.93 ms (2.64x), and a third token has come in at 5.5 s where the second took
7.1 s. Any A/B comparison should interleave (A, B, A, B) or report both
orderings; a plain A-then-B will flatter B.
"""

from __future__ import annotations

import json
import socket
from typing import Any, Optional

DEFAULT_SOCKET_PATH = "/tmp/k3_warm.sock"
DEFAULT_TIMEOUT_S = 900.0
_ENCODING = "utf-8"

COMMANDS = ("ping", "generate", "sequence", "golden_trace", "stats", "reset", "shutdown")


def envelope(
    cmd: str,
    *,
    ok: bool,
    run_index: int,
    config_run_count: int,
    elapsed_ms: float,
    result: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "cmd": cmd,
        "run_index": run_index,
        "config_run_count": config_run_count,
        "elapsed_ms": elapsed_ms,
        "result": result,
        "error": error,
    }


def send_line(conn: socket.socket, payload: dict[str, Any]) -> None:
    conn.sendall((json.dumps(payload) + "\n").encode(_ENCODING))


def recv_line(conn: socket.socket, timeout: float = DEFAULT_TIMEOUT_S) -> Optional[dict[str, Any]]:
    """Read one newline-terminated JSON object. None means the peer closed."""
    conn.settimeout(timeout)
    chunks: list[bytes] = []
    while True:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            raise TimeoutError(f"no complete line within {timeout}s")
        if not chunk:
            if not chunks:
                return None
            raise ConnectionError("peer closed mid-line")
        chunks.append(chunk)
        if b"\n" in chunk:
            break
    line = b"".join(chunks).split(b"\n", 1)[0]
    return json.loads(line.decode(_ENCODING))


def send_request(
    request: dict[str, Any],
    socket_path: str = DEFAULT_SOCKET_PATH,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Connect, send one request, read one response, close."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(socket_path)
        send_line(conn, request)
        response = recv_line(conn, timeout=timeout)
    if response is None:
        raise ConnectionError("server closed without responding")
    return response


def config_key(request: dict[str, Any]) -> str:
    """Stable identity for a complete command configuration.

    Used to count how many times an identical config has run this process, so
    a caller can tell a cold first run from a page-cache-warmed repeat.
    """
    # The command is part of the configuration. Omitting it made unrelated
    # parameterless requests such as ping and shutdown share a counter, and
    # could also conflate generate with sequence when their parameters match.
    items = sorted(request.items())
    return json.dumps(items, sort_keys=True, default=str)
