"""Socket round-trip tests for warm_server.py / warm_client.py against a FAKE
handler -- no checkpoint, no model weights, runs fast.

Exercises: request/response framing over the real Unix domain socket path,
config_key stability across key ordering, a client timeout surfacing as
TimeoutError, and the stale-vs-live socket cleanup decision in
warm_server._check_socket_path.
"""

from __future__ import annotations

import socket
import threading
import time
import uuid
from argparse import Namespace
from pathlib import Path

import pytest

import warm_client
import warm_handlers
import warm_protocol
import warm_server


@pytest.fixture
def socket_path():
    """A short-enough path for AF_UNIX (macOS caps sun_path around 104 bytes,
    well under pytest's temporary directory)."""
    path = Path(f"/tmp/warm_test_{uuid.uuid4().hex[:8]}.sock")
    yield path
    if path.exists():
        path.unlink()


class _StubCtx:
    def __init__(self) -> None:
        self.run_index = 0


def _echo_handle(ctx: _StubCtx, request: dict) -> dict:
    ctx.run_index += 1
    return warm_protocol.envelope(
        request.get("cmd", "unknown"),
        ok=True,
        run_index=ctx.run_index,
        config_run_count=1,
        elapsed_ms=0.0,
        result={"echo": request},
    )


def _start_stub_server(socket_path: Path) -> tuple[socket.socket, threading.Thread]:
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.bind(str(socket_path))
    server_sock.listen(5)
    thread = threading.Thread(
        target=warm_server._serve, args=(_StubCtx(), server_sock, _echo_handle), daemon=True
    )
    thread.start()
    return server_sock, thread


def _stop_stub_server(socket_path: Path, server_sock: socket.socket, thread: threading.Thread) -> None:
    try:
        warm_client.call("shutdown", socket_path=str(socket_path), timeout=5.0)
    except OSError:
        pass
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    server_sock.close()
    if socket_path.exists():
        socket_path.unlink()


def test_round_trip_echo(socket_path: Path) -> None:
    server_sock, thread = _start_stub_server(socket_path)
    try:
        response = warm_client.call("ping", socket_path=str(socket_path), timeout=5.0, foo="bar")
        assert response["ok"] is True
        assert response["cmd"] == "ping"
        assert response["result"]["echo"] == {"cmd": "ping", "foo": "bar"}
        assert response["run_index"] == 1

        response2 = warm_client.call("ping", socket_path=str(socket_path), timeout=5.0)
        assert response2["run_index"] == 2
    finally:
        _stop_stub_server(socket_path, server_sock, thread)


def test_client_disconnect_mid_request_does_not_kill_server(socket_path: Path) -> None:
    server_sock, thread = _start_stub_server(socket_path)
    try:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(str(socket_path))
        conn.sendall(b"not a complete line, no trailing newline")
        conn.close()
        time.sleep(0.2)
        assert thread.is_alive()

        response = warm_client.call("ping", socket_path=str(socket_path), timeout=5.0)
        assert response["ok"] is True
    finally:
        _stop_stub_server(socket_path, server_sock, thread)


def test_config_key_stable_across_key_ordering() -> None:
    a = warm_protocol.config_key({"cmd": "generate", "token_id": 5, "top_k": 16})
    b = warm_protocol.config_key({"top_k": 16, "cmd": "generate", "token_id": 5})
    assert a == b

    c = warm_protocol.config_key({"cmd": "generate", "token_id": 5, "top_k": 32})
    assert a != c

    assert warm_protocol.config_key({"cmd": "ping"}) != warm_protocol.config_key(
        {"cmd": "shutdown"}
    )


def test_compact_generate_disables_route_payload_only() -> None:
    class Context:
        def _run_token_step(self, *args, **kwargs):
            return {"args": args, "kwargs": kwargs}

    result = warm_handlers._cmd_generate(
        Context(), {"cmd": "generate", "token_id": 5, "include_routes": False}
    )
    assert result["args"][0] == 5
    assert result["kwargs"]["include_routes"] is False


class _RecordingTokenContext:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def _run_token_step(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        return {
            "token_text_in": "",
            "predicted_next_token_id": 7,
            "top5": [{"text": ""}],
            "wall_time_ms": 1.0,
            "expert_read_ms_total": 0.25,
        }


@pytest.mark.parametrize(
    ("request_data", "expected_policy"),
    [
        ({"cmd": "generate", "token_id": 5}, "always"),
        (
            {
                "cmd": "generate",
                "token_id": 5,
                "allocator_cache_policy": "never",
            },
            "never",
        ),
    ],
)
def test_generate_forwards_allocator_cache_policy(
    request_data: dict, expected_policy: str
) -> None:
    ctx = _RecordingTokenContext()

    warm_handlers._cmd_generate(ctx, request_data)

    assert ctx.calls[0]["kwargs"]["allocator_cache_policy"] == expected_policy


@pytest.mark.parametrize(
    ("request_data", "expected_policy"),
    [
        ({"cmd": "sequence", "num_tokens": 2}, "always"),
        (
            {
                "cmd": "sequence",
                "num_tokens": 2,
                "allocator_cache_policy": "never",
            },
            "never",
        ),
    ],
)
def test_sequence_forwards_allocator_cache_policy_to_every_step(
    request_data: dict, expected_policy: str
) -> None:
    ctx = _RecordingTokenContext()

    warm_handlers._cmd_sequence(ctx, request_data)

    assert len(ctx.calls) == 2
    assert [
        call["kwargs"]["allocator_cache_policy"] for call in ctx.calls
    ] == [expected_policy, expected_policy]


def test_sequence_forwards_grouped_composition_flags_to_every_step() -> None:
    ctx = _RecordingTokenContext()
    warm_handlers._cmd_sequence(
        ctx,
        {
            "cmd": "sequence",
            "num_tokens": 2,
            "direct_grouped_expert_ingestion": True,
            "persistent_grouped_workers": True,
            "double_buffered_grouped": True,
        },
    )
    assert len(ctx.calls) == 2
    for call in ctx.calls:
        assert call["kwargs"]["direct_grouped_expert_ingestion"] is True
        assert call["kwargs"]["persistent_grouped_workers"] is True
        assert call["kwargs"]["double_buffered_grouped"] is True


def test_invalid_allocator_cache_policy_is_rejected_before_token_execution() -> None:
    ctx = _RecordingTokenContext()

    with pytest.raises(ValueError, match="allocator_cache_policy"):
        warm_handlers._cmd_generate(
            ctx,
            {"cmd": "generate", "allocator_cache_policy": "sometimes"},
        )

    assert ctx.calls == []


def test_client_build_params_forwards_explicit_allocator_cache_policy() -> None:
    args = Namespace(
        token_id=None,
        num_tokens=None,
        last_layer=None,
        top_k=None,
        mla_latent=False,
        prefetch=False,
        prefetch_topk=None,
        expert_cache=False,
        compact=False,
        expert_cache_gib=None,
        expert_cache_experts_per_layer=None,
        expert_cache_policy=None,
        allocator_cache_policy="never",
        json=None,
    )

    assert warm_client._build_params(args) == {"allocator_cache_policy": "never"}


@pytest.mark.parametrize("command", ["generate", "sequence"])
@pytest.mark.parametrize("enabled", [False, True])
def test_direct_grouped_ingestion_flag_is_forwarded_default_off(
    command: str, enabled: bool
) -> None:
    ctx = _RecordingTokenContext()
    request = {"cmd": command}
    if command == "sequence":
        request["num_tokens"] = 2
    if enabled:
        request["direct_grouped_expert_ingestion"] = True

    if command == "generate":
        warm_handlers._cmd_generate(ctx, request)
    else:
        warm_handlers._cmd_sequence(ctx, request)

    assert ctx.calls
    assert all(
        call["kwargs"]["direct_grouped_expert_ingestion"] is enabled
        for call in ctx.calls
    )


def test_client_build_params_forwards_direct_grouped_ingestion() -> None:
    args = Namespace(
        token_id=None,
        num_tokens=None,
        last_layer=None,
        top_k=None,
        mla_latent=False,
        prefetch=False,
        prefetch_topk=None,
        expert_cache=False,
        compact=False,
        expert_cache_gib=None,
        expert_cache_experts_per_layer=None,
        expert_cache_policy=None,
        allocator_cache_policy=None,
        direct_grouped_expert_ingestion=True,
        json=None,
    )

    assert warm_client._build_params(args) == {
        "direct_grouped_expert_ingestion": True
    }


def test_double_grouped_buffers_can_use_persistent_workers_without_model_work() -> None:
    """The composition seam must configure both alternating native buffers."""
    context = warm_handlers.WarmContext.__new__(warm_handlers.WarmContext)
    context.grouped_expert_batches = None
    context.grouped_expert_batch = None
    context._grouped_expert_batch_workers = None
    context._grouped_expert_batches_workers = None
    batches = context._get_grouped_expert_batches(2, persistent_workers=True)
    try:
        assert len(batches) == 2
        assert all(batch.stats()["persistent_workers"] is True for batch in batches)
    finally:
        context.grouped_expert_batches = None
        context.grouped_expert_batch = None
        del batches


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"external_expert_ingestion": False}, "external_expert_ingestion"),
        ({"top_k": 8}, "top_k"),
        ({"expert_cache_enabled": True}, "expert_cache"),
        ({"prefetch": True}, "prefetch"),
        ({"profile_routed_experts": True}, "profile_routed_experts"),
        (
            {"routed_expert_capture_dir": Path("/tmp/capture")},
            "capture",
        ),
    ],
)
def test_direct_grouped_invalid_combinations_fail_before_model_work(
    overrides: dict, expected: str
) -> None:
    context = warm_handlers.WarmContext.__new__(warm_handlers.WarmContext)
    kwargs = {
        "token_id": 1,
        "last_layer": 1,
        "top_k": 16,
        "mla_latent": False,
        "prefetch": False,
        "prefetch_topk": 16,
        "external_expert_ingestion": True,
        "direct_grouped_expert_ingestion": True,
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=expected):
        context._run_token_step(**kwargs)


def test_client_timeout_surfaces_cleanly(socket_path: Path) -> None:
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.bind(str(socket_path))
    server_sock.listen(1)

    def _accept_and_stall() -> None:
        conn, _addr = server_sock.accept()
        time.sleep(2.0)
        conn.close()

    thread = threading.Thread(target=_accept_and_stall, daemon=True)
    thread.start()
    try:
        with pytest.raises(TimeoutError):
            warm_client.call("ping", socket_path=str(socket_path), timeout=0.2)
    finally:
        thread.join(timeout=5.0)
        server_sock.close()
        if socket_path.exists():
            socket_path.unlink()


def test_stale_socket_is_removed(socket_path: Path) -> None:
    dead_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead_sock.bind(str(socket_path))
    dead_sock.close()
    assert socket_path.exists()

    warm_server._check_socket_path(str(socket_path))
    assert not socket_path.exists()


def test_live_socket_is_refused(socket_path: Path) -> None:
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.bind(str(socket_path))
    server_sock.listen(1)
    try:
        with pytest.raises(SystemExit):
            warm_server._check_socket_path(str(socket_path))
    finally:
        server_sock.close()
        if socket_path.exists():
            socket_path.unlink()
