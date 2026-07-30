"""Lightweight loader for K3's official tiktoken vocabulary."""

from __future__ import annotations

import json
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe


PATTERN = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)


def load_tokenizer(directory: Path) -> tiktoken.Encoding:
    vocab_path = directory / "tiktoken.model"
    config = json.loads((directory / "tokenizer_config.json").read_text())
    ranks = load_tiktoken_bpe(str(vocab_path))
    overrides = {
        int(token_id): value["content"]
        for token_id, value in config["added_tokens_decoder"].items()
    }
    special_tokens = {
        overrides.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
        for token_id in range(len(ranks), len(ranks) + 256)
    }
    return tiktoken.Encoding(
        name="kimi-k3",
        pat_str=PATTERN,
        mergeable_ranks=ranks,
        special_tokens=special_tokens,
    )
