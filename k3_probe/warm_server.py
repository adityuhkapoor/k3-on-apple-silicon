#!/usr/bin/env python3
"""Long-lived warm process: load K3's resident weights ONCE, then answer
experiment requests over a Unix domain socket.

THE PROBLEM this solves: a fresh process spends ~100-146 s re-reading and
re-quantizing non-expert weights from SSD before it can measure anything, and
a typical A/B experiment pays that cost repeatedly. This server pays it
exactly once per process lifetime -- WarmContext (warm_handlers.py) builds the
resident, GPU-quantized weight cache -- and every request after that reuses
it.

TRANSPORT: a Unix domain socket. Each client connection sends exactly one
newline-delimited JSON request (see warm_protocol.py) and receives exactly
one newline-delimited JSON response, then the connection closes. Requests are
handled strictly one at a time on a single thread on purpose: concurrent
requests would interleave GPU work and timing measurements from unrelated
experiments, corrupting the very numbers this server exists to produce
cleanly.

USAGE:
  PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_server.py \\
      --max-resident-gib 62 --socket /tmp/k3_warm.sock
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
from pathlib import Path

import warm_protocol
from benchmark_multilayer import CACHE

# Production E2E peaks at ~59.20 GiB. Keep a narrow, tested guard rather than
# inheriting the older 70-GiB research default and reducing macOS headroom.
DEFAULT_MAX_RESIDENT_GIB = 62.0
LISTEN_BACKLOG = 5


def _check_socket_path(socket_path: str) -> None:
    """Refuse to start if a live server is already listening; clean up a
    stale socket file (no listener behind it) and continue otherwise."""
    path = Path(socket_path)
    if not path.exists():
        return
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(1.0)
        probe.connect(str(path))
    except OSError:
        print(f"warm_server: stale socket at {path}, removing it")
        path.unlink()
    else:
        raise SystemExit(
            f"warm_server: a live server is already listening on {path}, refusing to start"
        )
    finally:
        probe.close()


def _install_signal_handlers() -> None:
    def _on_signal(signum: int, _frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


def _handle_connection(ctx: object, conn: socket.socket, handle) -> dict | None:
    """Process one request/response over an accepted connection. Returns the
    parsed request dict if the round trip completed (even if handle() itself
    reported an error), or None if the client disconnected mid-request."""
    try:
        request = warm_protocol.recv_line(conn)
    except (TimeoutError, ConnectionError, OSError) as exc:
        print(f"warm_server: request read failed: {exc}", file=sys.stderr)
        return None
    if request is None:
        return None

    try:
        response = handle(ctx, request)
    except Exception as exc:  # noqa: BLE001 -- handle() is contracted not to raise; last resort
        response = warm_protocol.envelope(
            request.get("cmd", "unknown"),
            ok=False,
            run_index=getattr(ctx, "run_index", 0),
            config_run_count=0,
            elapsed_ms=0.0,
            error=f"unhandled {type(exc).__name__}: {exc}",
        )

    try:
        warm_protocol.send_line(conn, response)
    except OSError as exc:
        print(f"warm_server: response send failed: {exc}", file=sys.stderr)
        return None
    return request


def _serve(ctx: object, server_sock: socket.socket, handle) -> None:
    while True:
        conn, _addr = server_sock.accept()
        try:
            request = _handle_connection(ctx, conn, handle)
        finally:
            conn.close()
        if request is not None and request.get("cmd") == "shutdown":
            break


def _cleanup(server_sock: socket.socket, path: Path) -> None:
    try:
        server_sock.close()
    except OSError:
        pass
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--socket", default=warm_protocol.DEFAULT_SOCKET_PATH)
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument(
        "--warmup-fuse-kda-qkv",
        action="store_true",
        help="build the resident KDA QKV-only layout during warmup (experimental)",
    )
    parser.add_argument("--golden-nonce", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--expected-parent-pid", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--verbose-residency",
        action="store_true",
        help="print every resident tensor instead of GiB-level progress",
    )
    args = parser.parse_args()

    _check_socket_path(args.socket)
    _install_signal_handlers()

    from warm_handlers import WarmContext, handle

    ctx = WarmContext(
        args.cache,
        args.max_resident_gib,
        verbose_residency=args.verbose_residency,
        warmup_fuse_kda_qkv=args.warmup_fuse_kda_qkv,
    )
    if args.golden_nonce is not None:
        parent = Path(args.socket).parent
        if parent.stat().st_mode & 0o077:
            raise SystemExit("golden socket directory must have mode 0700")
        if args.expected_parent_pid != os.getppid():
            raise SystemExit("golden verifier parent PID mismatch")
        ctx.golden_handshake = {
            "pid": os.getpid(),
            "parent_pid": os.getppid(),
            "executable": str(Path(sys.executable).resolve()),
            "source_root": str(Path(__file__).resolve().parents[1]),
            "nonce": args.golden_nonce,
            "source_fingerprint": ctx.source_fingerprint,
            "checkpoint_fingerprint": ctx.checkpoint_fingerprint,
        }
    print(
        f"warm_server: ready -- resident={ctx.resident_gib:.2f} GiB, "
        f"load_time={ctx.load_time_s:.1f}s"
    )

    path = Path(args.socket)
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server_sock.bind(str(path))
        server_sock.listen(LISTEN_BACKLOG)
        print(f"warm_server: listening on {path}")
        try:
            _serve(ctx, server_sock, handle)
        except SystemExit:
            pass
    finally:
        _cleanup(server_sock, path)
        print("warm_server: shut down")


if __name__ == "__main__":
    main()
