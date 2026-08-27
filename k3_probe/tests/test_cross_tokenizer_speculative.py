import json
from pathlib import Path

import pytest

from cross_tokenizer_speculative import (
    PINNED_FILES,
    retokenize_continuation,
    verify_and_commit_cross_tokenizer,
    validate_pinned_model,
)


class ToyTokenizer:
    def decode(self, ids):
        return "".join(chr(96 + int(value)) for value in ids)

    def encode(self, text):
        return [ord(char) - 96 for char in text]


class ToyDraft:
    tokenizer = ToyTokenizer()

    def __init__(self, text):
        self.text = text

    def propose_text(self, context, max_new_tokens):
        return self.text


class ToyContext:
    tokenizer = ToyTokenizer()

    def __init__(self):
        self.committed = []
        self.attention_state_by_layer = {"old": "state"}

    def _run_token_step(self, token_id, *args, **kwargs):
        self.committed.append(token_id)
        return {"token_id_in": token_id}


def test_cross_tokenizer_retokenization_requires_exact_k3_prefix():
    tokenizer = ToyTokenizer()
    assert retokenize_continuation(tokenizer, [1, 2], "cd") == (3, 4)
    assert retokenize_continuation(tokenizer, [1, 2], "<|im_end|>") == ()


def test_partial_acceptance_emits_only_k3_replacement_and_replays_state():
    ctx = ToyContext()
    calls = []

    def verify(_ctx, token_ids, **_kwargs):
        calls.append(token_ids)
        if token_ids == [2, 3, 4, 5]:
            return {
                "steps": [
                    {"predicted_next_token_id": 3},
                    {"predicted_next_token_id": 9},
                    {"predicted_next_token_id": 5},
                    {"predicted_next_token_id": 6},
                ],
                "attention_state_by_layer": {"uncommitted": "wide"},
                "attention_state_by_position": [
                    {"exact": "pending"},
                    {"exact": "prefix"},
                    {"uncommitted": "two"},
                    {"uncommitted": "wide"},
                ],
            }
        raise AssertionError("partial acceptance must not rerun the target")

    result = verify_and_commit_cross_tokenizer(
        ctx, [1, 2], ToyDraft("cde"), width=3, last_layer=92,
        enabled=True, verify=verify,
    )
    assert result.accepted_draft_tokens == 1
    assert result.emitted_token_ids == (3, 9)
    assert calls == [[2, 3, 4, 5]]
    assert ctx.attention_state_by_layer == {"exact": "prefix"}
    assert ctx.committed == []


def test_full_acceptance_commits_wide_state_and_emits_bonus_without_replay():
    ctx = ToyContext()

    def verify(_ctx, token_ids, **_kwargs):
        assert token_ids == [2, 3, 4]
        return {
            "steps": [
                {"predicted_next_token_id": 3},
                {"predicted_next_token_id": 4},
                {"predicted_next_token_id": 8},
            ],
            "attention_state_by_layer": {"exact": "wide"},
        }

    result = verify_and_commit_cross_tokenizer(
        ctx, [1, 2], ToyDraft("cd"), width=2, last_layer=92,
        enabled=True, verify=verify,
    )
    assert result.accepted_draft_tokens == 2
    assert result.emitted_token_ids == (3, 4, 8)
    assert ctx.attention_state_by_layer == {"exact": "wide"}
    assert ctx.committed == []


def test_disabled_is_a_noop_and_fail_closed_does_not_emit_assistant_tokens():
    ctx = ToyContext()
    result = verify_and_commit_cross_tokenizer(
        ctx, [1], ToyDraft("bc"), width=2, last_layer=92,
        enabled=False, verify=lambda *_args, **_kwargs: pytest.fail("not called"),
    )
    assert result.fallback_reason == "disabled"
    assert ctx.committed == []
    assert ctx.attention_state_by_layer == {"old": "state"}

    def broken_verify(*_args, **_kwargs):
        raise AssertionError("target unavailable")

    result = verify_and_commit_cross_tokenizer(
        ctx, [1], ToyDraft("bc"), width=2, last_layer=92,
        enabled=True, verify=broken_verify,
    )
    assert result.emitted_token_ids == ()
    assert result.fallback_reason.startswith("fail_closed:")
    assert ctx.committed == []
    assert ctx.attention_state_by_layer == {"old": "state"}


def test_pinned_validator_rejects_missing_or_untrusted_files(tmp_path: Path):
    assert validate_pinned_model(tmp_path) == (False, "missing LICENSE")
    (tmp_path / "LICENSE").write_bytes(b"not official")
    assert validate_pinned_model(tmp_path)[0] is False
