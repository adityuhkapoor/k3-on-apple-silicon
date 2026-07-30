import hashlib

import warm_handlers


def _hash(label):
    return hashlib.sha256(label.encode()).hexdigest()


class FakeContext:
    def __init__(self):
        self.attention_state_by_layer = {1: object()}
        self.calls = []

    def reset(self):
        cleared = len(self.attention_state_by_layer)
        self.attention_state_by_layer = {}
        return {
            "cleared_attention_state_layers": cleared,
            "cleared_prefetcher": False,
            "resident_weights_untouched": True,
            "expert_cache_untouched": True,
        }

    def _run_token_step(self, token_id, **kwargs):
        self.calls.append((token_id, kwargs))
        self.attention_state_by_layer[1] = object()
        step = kwargs.get("golden_trace_step")
        result = {"predicted_next_token_id": token_id + 1}
        if step is not None:
            result["golden_observables"] = {
                "logits": {"dtype": "<f4", "shape": [4], "sha256": _hash(f"l{step}")},
                "final_hidden": {
                    "dtype": "<f4",
                    "shape": [4],
                    "sha256": _hash(f"h{step}"),
                },
                "routes_sha256": _hash(f"r{step}"),
                "kda_state_root_sha256": _hash(f"k{step}"),
                "mla_state_root_sha256": _hash(f"m{step}"),
                "execution_sites": [
                    {
                        "layer": 1,
                        "fill_count": 0,
                        "compute_count": 1,
                        "fallback_count": 0,
                    }
                ],
            }
        return result


def test_golden_trace_consumes_exact_prefix_then_decodes(monkeypatch):
    monkeypatch.setattr(warm_handlers, "_external_ingestion_enabled", lambda request: False)
    ctx = FakeContext()
    result = warm_handlers._cmd_golden_trace(
        ctx,
        {
            "input_token_ids": [10, 20, 30],
            "num_generated_tokens": 2,
            "last_layer": warm_handlers.DEFAULT_LAST_LAYER,
        },
    )
    assert result["reset_confirmed"] is True
    assert result["consumed_prefix_token_ids"] == [10, 20, 30]
    assert [token for token, _kwargs in ctx.calls] == [10, 20, 30, 31]
    assert [step["token_id_out"] for step in result["generated_steps"]] == [31, 32]
    assert result["fallback_used"] is False


def test_golden_trace_rejects_partial_depth():
    ctx = FakeContext()
    try:
        warm_handlers._cmd_golden_trace(
            ctx,
            {
                "input_token_ids": [10],
                "num_generated_tokens": 1,
                "last_layer": warm_handlers.DEFAULT_LAST_LAYER - 1,
            },
        )
    except ValueError as exc:
        assert "complete model depth" in str(exc)
    else:
        raise AssertionError("partial-depth golden trace was accepted")


def test_golden_trace_failure_discards_partial_recurrent_state(monkeypatch):
    monkeypatch.setattr(warm_handlers, "_external_ingestion_enabled", lambda request: False)
    ctx = FakeContext()

    def fail_after_state_update(token_id, **kwargs):
        ctx.attention_state_by_layer[1] = object()
        raise RuntimeError("injected")

    ctx._run_token_step = fail_after_state_update
    try:
        warm_handlers._cmd_golden_trace(
            ctx,
            {
                "input_token_ids": [10],
                "num_generated_tokens": 1,
                "last_layer": warm_handlers.DEFAULT_LAST_LAYER,
            },
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("injected trace failure did not propagate")
    assert ctx.attention_state_by_layer == {}
