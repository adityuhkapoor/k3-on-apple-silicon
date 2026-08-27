"""OpenAI-compatible HTTP server for DFlash speculative decoding on MLX.

Wraps `dflash.model_mlx.stream_generate` (MIT, https://github.com/z-lab/dflash)
in the subset of the OpenAI API that coding agents actually use, so a DFlash
target+draft pair can stand in for `mlx_lm.server`.

Response shapes intentionally mirror mlx_lm's server (notably `reasoning` on the
message/delta rather than `reasoning_content`) so existing clients need no changes.

Usage:
    python dflash_server.py \
        --model mlx-community/Qwen3.8-27B-4bit \
        --draft z-lab/Qwen3.8-27B-DFlash2 \
        --draft-bits 4 --block-size 5 --port 8124
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import mlx.core as mx

# MLX generation is single-stream and dflash patches module-level state during a
# run (see _GDNStateCapture), so every request must be serialized.
_GENERATION_LOCK = Lock()

_STATE: dict = {}


def _reasoning_kwargs(reasoning, enable_thinking, template):
    """Map request-level reasoning controls onto chat-template kwargs.

    Mirrors dflash.benchmark._reasoning_kwargs but driven by API fields rather
    than a CLI flag, and tolerant of templates that support neither knob.
    """
    kwargs = {}
    if enable_thinking is not None and "enable_thinking" in template:
        kwargs["enable_thinking"] = bool(enable_thinking)
    if reasoning is not None:
        for key in ("reasoning_effort", "reasoning_strength"):
            if key in template:
                kwargs[key] = reasoning
                break
    return kwargs


def _render_prompt(tokenizer, messages, reasoning, enable_thinking, tools):
    template = str(tokenizer.chat_template or "")
    kwargs = _reasoning_kwargs(reasoning, enable_thinking, template)
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )


def _eos_strings(tokenizer) -> tuple[str, ...]:
    """Decoded text of every EOS id.

    dflash detokenizes the stop token before finalizing, so its literal text
    (e.g. `<|im_end|>`) would otherwise surface in the response body.
    """
    out = set()
    for tid in getattr(tokenizer, "eos_token_ids", None) or ():
        try:
            if s := tokenizer.decode([tid]):
                out.add(s)
        except Exception:
            pass
    if tok := getattr(tokenizer, "eos_token", None):
        out.add(tok)
    return tuple(out)


class _ReasoningSplitter:
    """Splits a token stream into reasoning vs. content around the think tags.

    Qwen-style templates open the think block in the prompt itself, so the
    initial state is derived from the rendered prompt rather than assumed.
    Text is buffered by up to len(tag)-1 characters so a tag split across two
    generation chunks is still matched.
    """

    def __init__(self, tokenizer, prompt: str):
        self.end_tag = getattr(tokenizer, "_think_end", None) or "</think>"
        start_tag = getattr(tokenizer, "_think_start", None) or "<think>"
        # In reasoning state iff the prompt left a think block open.
        self.in_reasoning = prompt.rfind(start_tag) > prompt.rfind(self.end_tag)
        self._eos = _eos_strings(tokenizer)
        self._buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        """Returns (reasoning_text, content_text) safe to emit now."""
        for e in self._eos:
            text = text.replace(e, "")
        if not text:
            return "", ""
        if not self.in_reasoning:
            return "", text

        self._buf += text
        idx = self._buf.find(self.end_tag)
        if idx != -1:
            reasoning = self._buf[:idx]
            content = self._buf[idx + len(self.end_tag):]
            self._buf = ""
            self.in_reasoning = False
            return reasoning, content

        # Hold back a possible partial tag straddling the chunk boundary.
        hold = len(self.end_tag) - 1
        if len(self._buf) > hold:
            emit, self._buf = self._buf[:-hold], self._buf[-hold:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        rest, self._buf = self._buf, ""
        return (rest, "") if self.in_reasoning else ("", rest)


def _apply_stop(text: str, stop: list[str]) -> tuple[str, bool]:
    for s in stop:
        if s and s in text:
            return text[: text.index(s)], True
    return text, False


def _chat_response(*, cid, created, model, text, reasoning, finish_reason,
                   usage=None, stream=False):
    message = {"role": "assistant"}
    if text:
        message["content"] = text
    if reasoning:
        message["reasoning"] = reasoning

    body = {
        "id": cid,
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta" if stream else "message": message,
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        body["usage"] = usage
    return body


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter default logging
        if _STATE["verbose"]:
            super().log_message(fmt, *args)

    # -- helpers ---------------------------------------------------------
    def _send_json(self, obj, status=200):
        payload = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_error(self, status, message):
        self._send_json({"error": {"message": message, "type": "invalid_request_error"}}, status)

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            self._send_json({"status": "ok"})
        elif self.path.rstrip("/") == "/v1/models":
            self._send_json({
                "object": "list",
                "data": [{
                    "id": _STATE["model_id"],
                    "object": "model",
                    "created": _STATE["created"],
                    "owned_by": "dflash",
                }],
            })
        else:
            self._send_error(404, f"Unknown endpoint: {self.path}")

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send_error(404, f"Unknown endpoint: {self.path}")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send_error(400, f"Invalid JSON body: {e}")
            return

        messages = req.get("messages")
        if not messages:
            self._send_error(400, "'messages' is required")
            return

        stop = req.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]

        template_args = req.get("chat_template_args") or {}
        try:
            prompt = _render_prompt(
                _STATE["tokenizer"],
                messages,
                req.get("reasoning_effort", _STATE["reasoning"]),
                template_args.get("enable_thinking"),
                req.get("tools"),
            )
        except Exception as e:
            self._send_error(400, f"Failed to apply chat template: {e}")
            return

        params = {
            "max_tokens": int(req.get("max_tokens") or _STATE["max_tokens"]),
            "temperature": float(req.get("temperature", 0.0)),
            "top_p": float(req.get("top_p", 1.0)),
            "top_k": int(req.get("top_k", 0)),
        }

        if req.get("stream"):
            self._stream(prompt, params, stop, req)
        else:
            self._complete(prompt, params, stop, req)

    # -- generation ------------------------------------------------------
    def _generate(self, prompt, params):
        """Yields (chunk_text, response) under the global generation lock."""
        from dflash.model_mlx import stream_generate

        with _GENERATION_LOCK:
            yield from (
                (r.text, r)
                for r in stream_generate(
                    _STATE["model"],
                    _STATE["draft"],
                    _STATE["tokenizer"],
                    prompt,
                    block_size=_STATE["block_size"],
                    prefill_step_size=_STATE["prefill_step_size"],
                    **params,
                )
            )

    def _complete(self, prompt, params, stop, req):
        cid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        splitter = _ReasoningSplitter(_STATE["tokenizer"], prompt)

        reasoning_parts, content_parts = [], []
        finish_reason, prompt_tokens, completion_tokens = "stop", 0, 0
        t0 = time.perf_counter()

        try:
            for text, r in self._generate(prompt, params):
                reasoning, content = splitter.feed(text)
                if reasoning:
                    reasoning_parts.append(reasoning)
                if content:
                    content_parts.append(content)
                prompt_tokens = r.prompt_tokens
                completion_tokens = r.generation_tokens
                if r.finish_reason:
                    finish_reason = r.finish_reason
                if stop and _apply_stop("".join(content_parts), stop)[1]:
                    finish_reason = "stop"
                    break
        except Exception as e:
            self._send_error(500, f"Generation failed: {e}")
            return

        reasoning, content = splitter.flush()
        if reasoning:
            reasoning_parts.append(reasoning)
        if content:
            content_parts.append(content)

        text = "".join(content_parts)
        if stop:
            text, _ = _apply_stop(text, stop)

        elapsed = time.perf_counter() - t0
        if _STATE["verbose"]:
            tps = completion_tokens / elapsed if elapsed else 0
            print(f"[dflash] {completion_tokens} tok in {elapsed:.1f}s = {tps:.1f} tok/s")

        self._send_json(_chat_response(
            cid=cid, created=created, model=_STATE["model_id"],
            text=text, reasoning="".join(reasoning_parts),
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        ))

    def _stream(self, prompt, params, stop, req):
        cid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        splitter = _ReasoningSplitter(_STATE["tokenizer"], prompt)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def emit(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        def chunk(text="", reasoning="", finish_reason=None):
            return _chat_response(
                cid=cid, created=created, model=_STATE["model_id"],
                text=text, reasoning=reasoning,
                finish_reason=finish_reason, stream=True,
            )

        seen, finish_reason = [], "stop"
        completion_tokens, prompt_tokens = 0, 0
        t0 = time.perf_counter()

        try:
            for text, r in self._generate(prompt, params):
                reasoning, content = splitter.feed(text)
                prompt_tokens = r.prompt_tokens
                completion_tokens = r.generation_tokens

                if content and stop:
                    seen.append(content)
                    trimmed, hit = _apply_stop("".join(seen), stop)
                    if hit:
                        if trimmed:
                            emit(chunk(text=trimmed))
                        finish_reason = "stop"
                        break
                if reasoning or content:
                    emit(chunk(text=content, reasoning=reasoning))
                if r.finish_reason:
                    finish_reason = r.finish_reason
            else:
                reasoning, content = splitter.flush()
                if reasoning or content:
                    emit(chunk(text=content, reasoning=reasoning))
        except (BrokenPipeError, ConnectionResetError):
            return  # client hung up mid-stream
        except Exception as e:
            emit({"error": {"message": f"Generation failed: {e}"}})
            emit(chunk(finish_reason="stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        final = chunk(finish_reason=finish_reason)
        final["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        emit(final)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

        if _STATE["verbose"]:
            elapsed = time.perf_counter() - t0
            tps = completion_tokens / elapsed if elapsed else 0
            print(f"[dflash] {completion_tokens} tok in {elapsed:.1f}s = {tps:.1f} tok/s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--draft-bits", type=int, choices=[4, 8])
    p.add_argument("--block-size", type=int, default=5)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8124)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--prefill-step-size", type=int, default=2048)
    p.add_argument("--reasoning", default=None,
                   help="Default reasoning level (low/medium/xhigh) when the request omits one")
    p.add_argument("--served-model-name", default=None,
                   help="Name reported by /v1/models (defaults to --model)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    from dflash.benchmark import load_mlx_models

    print(f"Loading target: {args.model}")
    print(f"Loading draft:  {args.draft}")
    model, draft, tokenizer = load_mlx_models(args.model, args.draft, args.draft_bits)
    mx.eval(model.parameters())

    _STATE.update(
        model=model, draft=draft, tokenizer=tokenizer,
        model_id=args.served_model_name or args.model,
        block_size=args.block_size,
        prefill_step_size=args.prefill_step_size,
        max_tokens=args.max_tokens,
        reasoning=args.reasoning,
        verbose=args.verbose,
        created=int(time.time()),
    )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"DFlash server ready on http://{args.host}:{args.port} (block_size={args.block_size})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
