"""Fail-closed cross-tokenizer speculative drafting for K3.

This is a small, default-off integration layer for the exact layer-major
verifier.  It adapts the public Deltafin design (text-only assistant
proposals, re-tokenization by the target tokenizer, admission before wide
proposals, and transactional partial-match handling) rather than copying its
implementation.  Deltafin attribution: https://github.com/gavamedia/deltafin.

K3 remains the sole authority: the assistant never supplies an emitted token.
The verifier is called first, and a partial result is committed only by a
fresh ordinary K3 replay at the accepted boundary.  That replay is
intentionally conservative while KDA/MLA state snapshots are still being
qualified.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
MIRROR_ID = "gitee.com/hf-models/Qwen3-0.6B-Base"
MIRROR_REVISION = "15c1898c3109c305f9f13cd74555b04ff204dada"
DEFAULT_CACHE = Path("~").expanduser() / "Library" / "Caches" / "k3-draft-models"

# Data-only, safetensors-only allowlist.  No repository Python is downloaded
# or executed.  Values are pinned to the official Qwen revision above.
PINNED_FILES = {
    "LICENSE": (11_343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "config.json": (727, "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59"),
    "generation_config.json": (138, "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8"),
    "merges.txt": (1_671_853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    "model.safetensors": (1_192_135_096, "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
    "tokenizer.json": (7_031_645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    # The independent Gitee mirror pins the same tokenizer data at a slightly
    # older metadata-only config revision; tokenizer.json itself is identical.
    "tokenizer_config.json": (9_675, "5a7303fcb1a27ede63134a2cbd61d5282c247ca6d769ce4746d4ffa124aedd63"),
    "vocab.json": (2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
CHUNK = 8 << 20


class DraftModelUnavailable(RuntimeError):
    """The optional assistant cannot be used; callers must fall back."""


class TextTokenizer(Protocol):
    def decode(self, ids: list[int]) -> str: ...
    def encode(self, text: str) -> list[int]: ...


class TextDraftModel(Protocol):
    tokenizer: TextTokenizer

    def propose_text(self, context: str, max_new_tokens: int) -> str: ...


@dataclass(frozen=True)
class DraftProposal:
    token_ids: tuple[int, ...]
    text: str
    latency_ms: float
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION


@dataclass(frozen=True)
class SpeculativeResult:
    emitted_token_ids: tuple[int, ...]
    accepted_draft_tokens: int
    proposed_token_ids: tuple[int, ...]
    proposal_latency_ms: float
    verifier_result: dict | None
    fallback_reason: str | None


class Qwen3AdmissionDrafter:
    """Lazy local-only adapter for the pinned official Qwen3 assistant."""

    def __init__(self, directory: Path = DEFAULT_CACHE, device: str = "cpu"):
        valid, reason = validate_pinned_model(Path(directory))
        if not valid:
            raise DraftModelUnavailable(reason or "invalid pinned Qwen3 cache")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise DraftModelUnavailable(
                "Qwen3 drafting requires optional torch and transformers"
            ) from exc
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.float16,
        ).to(device).eval()

    def propose_text(self, context: str, max_new_tokens: int) -> str:
        encoded = self.tokenizer(context, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        with self._torch.inference_mode():
            generated = self.model.generate(
                **encoded, max_new_tokens=int(max_new_tokens), do_sample=False,
                use_cache=True, pad_token_id=self.tokenizer.eos_token_id,
            )
        new_ids = generated[0, encoded["input_ids"].shape[1] :].tolist()
        return self.tokenizer.decode(new_ids, skip_special_tokens=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def validate_pinned_model(directory: Path) -> tuple[bool, str | None]:
    """Validate every byte and the built-in, data-only Qwen config."""
    directory = Path(directory)
    for name, (size, expected_hash) in PINNED_FILES.items():
        path = directory / name
        if not path.is_file():
            return False, f"missing {name}"
        if path.stat().st_size != size:
            return False, f"{name} has unexpected size"
        if _sha256(path) != expected_hash:
            return False, f"{name} has unexpected sha256"
    try:
        config = json.loads((directory / "config.json").read_text())
    except (OSError, ValueError) as exc:
        return False, f"invalid config: {exc}"
    if config.get("model_type") != "qwen3" or config.get("auto_map"):
        return False, "config is not built-in qwen3 data-only"
    return True, None


def download_pinned_qwen3_06b(destination: Path = DEFAULT_CACHE) -> Path:
    """Download only the pinned official 0.6B files, atomically.

    Existing invalid directories are never replaced.  Each response is size
    bounded, fsynced, hash checked, and published only after the full manifest
    validates.  This is deliberately independent of Hugging Face repository
    code and does not follow arbitrary filenames.
    """
    destination = Path(destination)
    valid, reason = validate_pinned_model(destination)
    if valid:
        return destination
    if destination.exists() or destination.is_symlink():
        # A pre-created empty cache directory is a harmless installation
        # target; any non-empty or invalid existing cache is never replaced.
        if destination.is_dir() and not any(destination.iterdir()):
            destination.rmdir()
        else:
            raise DraftModelUnavailable(f"refusing invalid existing cache: {reason}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        base = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/"
        for name, (expected_size, expected_hash) in PINNED_FILES.items():
            path = temporary / name
            request = urllib.request.Request(
                base + name + "?download=true",
                headers={"User-Agent": "k3-probe-pinned-draft/1"},
            )
            received = 0
            digest = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=120) as response, path.open("xb") as target:
                while block := response.read(CHUNK):
                    received += len(block)
                    if received > expected_size:
                        raise DraftModelUnavailable(f"{name} exceeded pinned size")
                    target.write(block)
                    digest.update(block)
                target.flush()
                os.fsync(target.fileno())
            if received != expected_size or digest.hexdigest() != expected_hash:
                raise DraftModelUnavailable(f"{name} failed pinned size/hash check")
        manifest = {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "files": {name: {"size": size, "sha256": digest} for name, (size, digest) in PINNED_FILES.items()},
            "total_bytes": sum(size for size, _ in PINNED_FILES.values()),
        }
        (temporary / "k3-draft-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        valid, reason = validate_pinned_model(temporary)
        if not valid:
            raise DraftModelUnavailable(reason or "download validation failed")
        os.replace(temporary, destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def retokenize_continuation(k3_tokenizer: TextTokenizer, context_ids: list[int], draft_text: str) -> tuple[int, ...]:
    """Map assistant text back to K3 only when the context prefix is stable."""
    if not draft_text or "<|im_" in draft_text:
        return ()
    context_text = k3_tokenizer.decode(context_ids)
    combined = k3_tokenizer.encode(context_text + draft_text)
    if combined[: len(context_ids)] != context_ids:
        return ()
    suffix = tuple(int(value) for value in combined[len(context_ids) :])
    return suffix


def propose_cross_tokenizer(model: TextDraftModel, k3_tokenizer: TextTokenizer, context_ids: list[int], width: int) -> DraftProposal:
    started = time.perf_counter()
    context_text = k3_tokenizer.decode(context_ids)
    text = model.propose_text(context_text, max_new_tokens=width)
    token_ids = retokenize_continuation(k3_tokenizer, context_ids, text)[:width]
    return DraftProposal(token_ids=token_ids, text=text, latency_ms=(time.perf_counter() - started) * 1000)


def verify_and_commit_cross_tokenizer(
    ctx,
    context_token_ids: list[int],
    drafter: TextDraftModel,
    *,
    width: int = 2,
    last_layer: int,
    enabled: bool = False,
    verify: Callable[..., dict],
) -> SpeculativeResult:
    """Propose, target-verify, then atomically commit an exact target state.

    ``ctx`` must represent the state *before* ``context_token_ids[-1]``; that
    final ID is the pending target input. The target evaluates
    ``[pending, *drafts]``. A fully accepted window commits that verifier's
    final state directly and emits the accepted drafts plus its bonus token.
    A partial match selects the verifier's immutable state snapshot after
    ``[pending, *accepted_drafts]``, immediately before the replacement token.
    Candidate code never mutates the live context before a complete verified
    state mapping is ready.
    """
    if not enabled:
        return SpeculativeResult((), 0, (), 0.0, None, "disabled")
    if width < 1:
        raise ValueError("width must be positive")
    if not context_token_ids:
        return SpeculativeResult((), 0, (), 0.0, None, "missing_context_seed")
    try:
        proposal = propose_cross_tokenizer(drafter, ctx.tokenizer, context_token_ids, width)
        if not proposal.token_ids:
            return SpeculativeResult((), 0, (), proposal.latency_ms, None, "empty_or_unstable_retokenization")
        # The verifier's first row predicts the first draft token from the
        # already-committed context seed; subsequent rows predict each next
        # draft token.  This keeps the verifier's existing token-window
        # contract intact and makes the target comparison causal.
        verified = verify(
            ctx, [context_token_ids[-1], *proposal.token_ids], last_layer=last_layer
        )
        steps = verified.get("steps", [])
        accepted = 0
        while accepted < len(proposal.token_ids) and accepted < len(steps):
            if int(steps[accepted]["predicted_next_token_id"]) != proposal.token_ids[accepted]:
                break
            accepted += 1
        if len(steps) < len(proposal.token_ids) + 1:
            raise RuntimeError("target verifier returned too few causal rows")
        if accepted == len(proposal.token_ids):
            committed = verified
            emitted = [
                *proposal.token_ids,
                int(steps[len(proposal.token_ids)]["predicted_next_token_id"]),
            ]
        else:
            prefix_states = verified.get("attention_state_by_position")
            if (
                not isinstance(prefix_states, list)
                or accepted >= len(prefix_states)
                or not isinstance(prefix_states[accepted], dict)
            ):
                raise RuntimeError("target verifier returned no prefix state")
            committed = {
                "attention_state_by_layer": prefix_states[accepted],
            }
            replacement = int(steps[accepted]["predicted_next_token_id"])
            emitted = [*proposal.token_ids[:accepted], replacement]
        next_states = committed.get("attention_state_by_layer")
        if not isinstance(next_states, dict):
            raise RuntimeError("target verifier returned no commit-ready state")
        ctx.attention_state_by_layer = dict(next_states)
        return SpeculativeResult(
            tuple(emitted),
            accepted,
            proposal.token_ids,
            proposal.latency_ms,
            verified,
            None,
        )
    except Exception as exc:
        # Keep the fail-closed boundary while retaining a compact diagnostic
        # for experiment artifacts.  The message is never used to authorize
        # a token or to select a fallback path.
        detail = str(exc).replace("\n", " ")[:240]
        suffix = f":{detail}" if detail else ""
        return SpeculativeResult(
            (), 0, (), 0.0, None, f"fail_closed:{type(exc).__name__}{suffix}"
        )
