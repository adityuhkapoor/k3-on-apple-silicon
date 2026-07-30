"""Tests for the grouped/fused KDA Q/K/V quantized projection path.

kda.kda_step (see kda.py) can compute q_proj, k_proj, and v_proj either as
three independent quantized_linear.linear() calls (the original path, still
the default) or, when `grouped_qkv=True` and the weights dict carries a real
`quantized_linear.GroupedQuantizedWeight` under the "qkv_group" key, as one
batched `mx.quantized_matmul` via `kda.grouped_kda_qkv` /
`quantized_linear.grouped_linear`. METHODOLOGY.md and
benchmark_results/KDA_MLA_BOTTLENECK_ANALYSIS_2026-07-28.md identify these
three projections (plus output-gate and output) as 55.4%/82.8% of KDA's
internal diagnostic time and name "KDA Q/K/V projection launch fusion or
batching" as optimization priority #1, with the explicit constraint that any
candidate must "concatenate or batch the three quantized projections without
changing per-row quantization math or output ordering" -- i.e. it must be
lossless, not merely close.

Status note: at the time this file was first written, no such API existed
anywhere in this tree. It has since been added concurrently in this shared
workspace (kda.grouped_kda_qkv/kda_step's grouped_qkv kwarg,
quantized_linear.GroupedQuantizedWeight/group_quantized_weights/
grouped_linear, and resident_weights.ResidentWeightCache's
group_kda_qkv/_group_kda_qkv_weights wiring), so most tests below now
exercise the real production implementation directly rather than a guessed
signature. The discovery/skip machinery (_require_grouped_qkv,
_discover_grouped_qkv) is kept anyway: it is what makes this file degrade
to a clean skip, rather than a collection error, if run against a checkout
where this feature is reverted or not yet present -- e.g. a different
branch, or a partial/interrupted sync of this shared workspace.

This file is test-only: it never edits kda.py, quantized_linear.py,
resident_weights.py, benchmark_multilayer.py, or warm_handlers.py. Besides
calling the real production entry points directly (kda.grouped_kda_qkv,
kda.kda_step(..., grouped_qkv=...), quantized_linear.group_quantized_weights/
grouped_linear, resident_weights.ResidentWeightCache), it also keeps a
test-local mirror of kda_step's body (_kda_step_with_grouped) that
substitutes the discovered grouped/fused call for the three independent
projections, so exact output/state equivalence can additionally be checked
against a from-scratch reimplementation, not only against kda_step's own
internal dispatch.

Call-convention note: _invoke_grouped tries a short, explicit list of
plausible call conventions before giving up, in case a future revision
changes grouped_kda_qkv's signature; a real signature mismatch raises an
informative AssertionError (not a skip), same philosophy documented in
test_external_expert_reader.py's module docstring: a failure here is the
intended signal to update this file, not a bug in it.
"""

from __future__ import annotations

import gc
import inspect

import mlx.core as mx
import numpy as np
import pytest

import kda
import quantized_linear
import resident_weights
from quantized_linear import linear as _quantized_linear

GroupedQuantizedWeight = getattr(quantized_linear, "GroupedQuantizedWeight", type(None))
grouped_linear = getattr(quantized_linear, "grouped_linear", None)
group_quantized_weights = getattr(quantized_linear, "group_quantized_weights", None)

HEADS = kda.HEADS
HEAD_DIM = kda.HEAD_DIM
PROJECTION = kda.PROJECTION
CONV_KERNEL = kda.CONV_KERNEL

QUANTIZE_GROUP_SIZE = 64
QUANTIZE_BITS = 8
QUANTIZE_MODE = "affine"
HIDDEN_SIZE = 128  # multiple of QUANTIZE_GROUP_SIZE, small enough to be fast
DECAY_RANK = 64  # multiple of QUANTIZE_GROUP_SIZE

# Candidate spellings for the not-yet-existing optional API, on the kda
# module. Update this tuple (and _invoke_grouped's call-convention attempts
# below) once a real implementation lands under a different name/signature.
_CANDIDATE_ATTR_NAMES = (
    "grouped_kda_qkv",
    "fused_kda_qkv",
    "grouped_qkv_projection",
    "kda_qkv_grouped",
    "batched_kda_qkv",
    "grouped_qkv",
)


def _discover_grouped_qkv():
    for name in _CANDIDATE_ATTR_NAMES:
        candidate = getattr(kda, name, None)
        if callable(candidate):
            return name, candidate
    return None, None


def _require_grouped_qkv():
    name, fn = _discover_grouped_qkv()
    if fn is None:
        pytest.skip(
            "no grouped/fused KDA Q/K/V projection API found on the kda "
            f"module (tried: {', '.join(_CANDIDATE_ATTR_NAMES)}). This suite "
            "auto-activates the moment one of these names is added -- see "
            "this file's module docstring."
        )
    return name, fn


def _normalize_qkv_result(result):
    if isinstance(result, dict):
        return result["q"], result["k"], result["v"]
    q, k, v = result
    return q, k, v


def _invoke_grouped(fn, hidden, weights):
    """Try a short list of plausible call conventions for the unstandardized
    grouped/fused API. Only TypeError (arity/kwarg mismatch) advances to the
    next attempt; any other exception is a real failure and propagates."""
    attempts = (
        lambda: fn(hidden, weights),
        lambda: fn(hidden, weights["q_proj"], weights["k_proj"], weights["v_proj"]),
        lambda: fn(
            hidden,
            q_weight=weights["q_proj"],
            k_weight=weights["k_proj"],
            v_weight=weights["v_proj"],
        ),
    )
    last_error = None
    for attempt in attempts:
        try:
            result = attempt()
            break
        except TypeError as exc:
            last_error = exc
            continue
    else:
        raise AssertionError(
            "grouped/fused KDA Q/K/V API exists but none of the call "
            f"conventions this test file tries matched its signature (last "
            f"TypeError: {last_error}). Update _invoke_grouped in "
            "test_grouped_kda_qkv.py to match the real signature."
        )
    return _normalize_qkv_result(result)


def _dense(rng, rows, cols, dtype=mx.float16, scale=0.05):
    return mx.array(
        (rng.standard_normal((rows, cols)).astype(np.float32) * scale), dtype=dtype
    )


def _maybe_quantize(weight, quantize):
    if not quantize:
        mx.eval(weight)
        return weight
    quantized, scales, biases = mx.quantize(
        weight, group_size=QUANTIZE_GROUP_SIZE, bits=QUANTIZE_BITS, mode=QUANTIZE_MODE
    )
    mx.eval(quantized, scales, biases)
    return (quantized, scales, biases, QUANTIZE_BITS, QUANTIZE_GROUP_SIZE, QUANTIZE_MODE)


def _make_qkv_weights(rng, hidden_size=HIDDEN_SIZE, quantize=False):
    """The three projection weights grouped_kda_qkv would replace, in either
    the plain dense mx.array form or resident_weights.py's resident
    (quantized, scales, biases, bits, group_size, mode) tuple convention."""
    weights = {
        "q_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "k_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "v_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
    }
    if quantize and group_quantized_weights is not None:
        weights["qkv_group"] = group_quantized_weights(
            [weights["q_proj"], weights["k_proj"], weights["v_proj"]]
        )
    return weights


def _make_full_kda_weights(rng, hidden_size=HIDDEN_SIZE, quantize=False):
    """A complete weights dict matching kda.kda_step's expected keys, real-
    shaped (HEADS=96/HEAD_DIM=128/PROJECTION=12288 from kda.py's own
    constants) but with a small synthetic hidden_size so tests run fast.
    `quantize` mirrors resident_weights.py's QUANTIZABLE_SUFFIXES set: every
    2D projection is quantized (or left dense), while conv1d kernels,
    A_log, dt_bias, and o_norm are never quantized, exactly like real
    residency."""
    weights = {
        "q_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "k_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "v_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "g_proj": _maybe_quantize(_dense(rng, PROJECTION, hidden_size), quantize),
        "f_a_proj": _maybe_quantize(_dense(rng, DECAY_RANK, hidden_size), quantize),
        "f_b_proj": _maybe_quantize(_dense(rng, PROJECTION, DECAY_RANK), quantize),
        "b_proj": _maybe_quantize(_dense(rng, HEADS, hidden_size), quantize),
        "o_proj": _maybe_quantize(_dense(rng, hidden_size, PROJECTION), quantize),
        "q_conv1d": mx.array(
            rng.standard_normal((PROJECTION, 1, CONV_KERNEL)).astype(np.float32) * 0.1,
            dtype=mx.float32,
        ),
        "k_conv1d": mx.array(
            rng.standard_normal((PROJECTION, 1, CONV_KERNEL)).astype(np.float32) * 0.1,
            dtype=mx.float32,
        ),
        "v_conv1d": mx.array(
            rng.standard_normal((PROJECTION, 1, CONV_KERNEL)).astype(np.float32) * 0.1,
            dtype=mx.float32,
        ),
        "A_log": mx.array(
            rng.standard_normal(128).astype(np.float32) * 0.1, dtype=mx.float32
        ),
        "dt_bias": mx.array(
            rng.standard_normal(PROJECTION).astype(np.float32) * 0.1, dtype=mx.float32
        ),
        "o_norm": mx.ones(HEAD_DIM, dtype=mx.float32),
    }
    for value in weights.values():
        if isinstance(value, tuple):
            mx.eval(*value[:3])
        else:
            mx.eval(value)
    if quantize and group_quantized_weights is not None:
        weights["qkv_group"] = group_quantized_weights(
            [weights["q_proj"], weights["k_proj"], weights["v_proj"]]
        )
    return weights


def _random_hidden(seed, hidden_size=HIDDEN_SIZE):
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal(hidden_size).astype(np.float32), dtype=mx.float16)


def _reference_qkv(hidden, weights):
    q = _quantized_linear(hidden, weights["q_proj"])
    k = _quantized_linear(hidden, weights["k_proj"])
    v = _quantized_linear(hidden, weights["v_proj"])
    mx.eval(q, k, v)
    return q, k, v


def _kda_step_with_grouped(hidden, weights, state, grouped_fn):
    """Test-local mirror of kda.kda_step's body with the three independent
    q/k/v quantized_linear calls replaced by the discovered grouped/fused
    API. Everything else is copied verbatim from kda.py so a divergence can
    only come from the substituted projections, not from this harness
    reimplementing unrelated math differently."""
    q_projected, k_projected, v_projected = _invoke_grouped(grouped_fn, hidden, weights)
    q, q_state = kda.causal_conv_step(q_projected, state.q_conv, weights["q_conv1d"])
    k, k_state = kda.causal_conv_step(k_projected, state.k_conv, weights["k_conv1d"])
    v, v_state = kda.causal_conv_step(v_projected, state.v_conv, weights["v_conv1d"])
    raw_decay = _quantized_linear(
        _quantized_linear(hidden, weights["f_a_proj"]), weights["f_b_proj"]
    )
    raw_beta = _quantized_linear(hidden, weights["b_proj"])
    output, recurrent = kda.recurrent_kda_step(
        q,
        k,
        v,
        raw_decay,
        raw_beta,
        weights["A_log"],
        weights["dt_bias"],
        state.recurrent,
    )
    output_gate = _quantized_linear(hidden, weights["g_proj"])
    output = kda.rms_norm(output, weights["o_norm"]) * mx.sigmoid(
        output_gate.reshape(HEADS, HEAD_DIM)
    )
    output = _quantized_linear(output.reshape(PROJECTION), weights["o_proj"])
    return output, kda.KDAState(recurrent, q_state, k_state, v_state)


# ---------------------------------------------------------------------------
# Exact Q/K/V match: dense weights, multiple seeds, multiple inputs per seed.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 20260728])
def test_grouped_qkv_matches_independent_projections_dense_weights(seed):
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(seed)
    weights = _make_qkv_weights(rng, quantize=False)
    for input_index in range(4):
        hidden = _random_hidden(seed * 1000 + input_index)
        ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)
        q, k, v = _invoke_grouped(fn, hidden, weights)
        mx.eval(q, k, v)
        np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))
        np.testing.assert_array_equal(np.asarray(k), np.asarray(ref_k))
        np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))


# ---------------------------------------------------------------------------
# Exact Q/K/V match: resident quantized (quantized, scales, biases, bits,
# group_size, mode) tuple weights -- resident_weights.py's convention.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [11, 12, 13, 20260729])
def test_grouped_qkv_matches_independent_projections_resident_quantized_weights(seed):
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(seed)
    weights = _make_qkv_weights(rng, quantize=True)
    for input_index in range(4):
        hidden = _random_hidden(seed * 1000 + input_index)
        ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)
        q, k, v = _invoke_grouped(fn, hidden, weights)
        mx.eval(q, k, v)
        np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))
        np.testing.assert_array_equal(np.asarray(k), np.asarray(ref_k))
        np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))


def test_grouped_qkv_shapes_and_dtypes_match_independent_projections():
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(20260730)
    for quantize in (False, True):
        weights = _make_qkv_weights(rng, quantize=quantize)
        hidden = _random_hidden(9001)
        ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)
        q, k, v = _invoke_grouped(fn, hidden, weights)
        mx.eval(q, k, v)
        for grouped_array, reference_array, label in (
            (q, ref_q, "q"),
            (k, ref_k, "k"),
            (v, ref_v, "v"),
        ):
            assert grouped_array.shape == reference_array.shape, (
                f"{label} shape mismatch (quantize={quantize}): "
                f"{grouped_array.shape} != {reference_array.shape}"
            )
            assert grouped_array.shape == (PROJECTION,), (
                f"{label} shape is not the expected (PROJECTION,) = "
                f"({PROJECTION},): got {grouped_array.shape}"
            )
            assert grouped_array.dtype == reference_array.dtype, (
                f"{label} dtype mismatch (quantize={quantize}): "
                f"{grouped_array.dtype} != {reference_array.dtype}"
            )


# ---------------------------------------------------------------------------
# Lazy evaluation: construction must not force an internal mx.eval.
# ---------------------------------------------------------------------------


def test_grouped_qkv_does_not_eagerly_evaluate_internally():
    """kda_step relies on q/k/v projections staying lazy until it reaches
    its own later eval boundaries (see kda_step_profiled's explicit stage
    barriers) so MLX can fuse/overlap them; a grouped/fused implementation
    that secretly synchronizes on construction would defeat its own
    purpose. Monkeypatch mx.eval for the duration of one call to prove the
    real one is never invoked internally, then restore it immediately."""
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(20260731)
    weights = _make_qkv_weights(rng, quantize=False)
    hidden = _random_hidden(20260731)

    real_eval = mx.eval
    call_count = {"n": 0}

    def _counting_eval(*args, **kwargs):
        call_count["n"] += 1
        return real_eval(*args, **kwargs)

    mx.eval = _counting_eval
    try:
        q, k, v = _invoke_grouped(fn, hidden, weights)
    finally:
        mx.eval = real_eval

    assert call_count["n"] == 0, (
        "grouped/fused KDA Q/K/V construction called mx.eval internally "
        f"({call_count['n']} time(s)) -- this defeats the point of batching/"
        "fusing the three projections, since production kda_step keeps "
        "every projection lazy until its own later eval boundaries."
    )
    mx.eval(q, k, v)  # still computable after the fact
    ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)
    np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))
    np.testing.assert_array_equal(np.asarray(k), np.asarray(ref_k))
    np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))


# ---------------------------------------------------------------------------
# Lifetime: results stay correct after every Python wrapper/temporary
# involved in construction is dropped and garbage-collected (mirrors
# test_external_expert_reader.py's Gate 4 tests for the external-buffer
# ingestion bridge).
# ---------------------------------------------------------------------------


def test_grouped_qkv_arrays_survive_after_temporaries_are_gced():
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(20260732)
    weights = _make_qkv_weights(rng, quantize=True)
    hidden = _random_hidden(20260732)
    ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)

    def _build_without_retaining_wrapper_objects():
        local_weights = dict(weights)  # throwaway wrapper reference
        result = _invoke_grouped(fn, hidden, local_weights)
        del local_weights
        return result

    q, k, v = _build_without_retaining_wrapper_objects()
    gc.collect()
    gc.collect()
    mx.eval(q, k, v)
    np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))
    np.testing.assert_array_equal(np.asarray(k), np.asarray(ref_k))
    np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))


def test_grouped_qkv_derived_views_survive_after_originals_and_gc():
    """Slice a derived view out of each returned array, drop every other
    reference (including the returned tuple itself), force GC, and only
    then evaluate the views."""
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(20260733)
    weights = _make_qkv_weights(rng, quantize=True)
    hidden = _random_hidden(20260733)
    ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)

    q, k, v = _invoke_grouped(fn, hidden, weights)
    views = {"q": q[:4], "k": k[:4], "v": v[:4]}
    del q, k, v
    for _ in range(3):
        gc.collect()
    mx.eval(*views.values())
    np.testing.assert_array_equal(np.asarray(views["q"]), np.asarray(ref_q)[:4])
    np.testing.assert_array_equal(np.asarray(views["k"]), np.asarray(ref_k)[:4])
    np.testing.assert_array_equal(np.asarray(views["v"]), np.asarray(ref_v)[:4])


# ---------------------------------------------------------------------------
# Memory: repeated calls must not grow active Metal memory (mirrors
# test_external_expert_reader.py's leak-loop gate).
# ---------------------------------------------------------------------------


def test_grouped_qkv_repeated_calls_do_not_grow_active_memory():
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(20260734)
    weights = _make_qkv_weights(rng, quantize=True)
    iterations = 40
    mx.clear_cache()
    samples = []
    for i in range(iterations):
        hidden = _random_hidden(30000 + i)
        q, k, v = _invoke_grouped(fn, hidden, weights)
        mx.eval(q, k, v)
        del q, k, v, hidden
        gc.collect()
        mx.clear_cache()
        samples.append(mx.get_active_memory())

    warmup_max = max(samples[: max(1, iterations // 4)])
    steady = samples[iterations // 4 :]
    tolerance_bytes = 4 * 2**20
    assert max(steady) <= warmup_max + tolerance_bytes, (
        f"active memory grew across {iterations} grouped-qkv calls: "
        f"warmup_max={warmup_max} steady_samples={steady}"
    )


# ---------------------------------------------------------------------------
# Full kda_step integration: exact output AND exact state (recurrent,
# q_conv, k_conv, v_conv) across several recurrent steps, dense and
# resident-quantized weights, versus the real unmodified kda.kda_step.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize", [False, True])
def test_grouped_kda_step_matches_production_kda_step_over_recurrent_steps(quantize):
    _name, fn = _require_grouped_qkv()
    rng = np.random.default_rng(40000 + int(quantize))
    weights = _make_full_kda_weights(rng, quantize=quantize)

    production_state = kda.KDAState.zeros()
    grouped_state = kda.KDAState.zeros()
    for step in range(4):
        hidden = _random_hidden(50000 + step)
        production_output, production_state = kda.kda_step(
            hidden, weights, production_state
        )
        grouped_output, grouped_state = _kda_step_with_grouped(
            hidden, weights, grouped_state, fn
        )
        mx.eval(production_output, grouped_output)
        np.testing.assert_array_equal(
            np.asarray(production_output),
            np.asarray(grouped_output),
            err_msg=f"kda_step output diverged at step {step} (quantize={quantize})",
        )
        for field in ("recurrent", "q_conv", "k_conv", "v_conv"):
            production_value = getattr(production_state, field)
            grouped_value = getattr(grouped_state, field)
            mx.eval(production_value, grouped_value)
            np.testing.assert_array_equal(
                np.asarray(production_value),
                np.asarray(grouped_value),
                err_msg=(
                    f"KDAState.{field} diverged at step {step} "
                    f"(quantize={quantize})"
                ),
            )


# ---------------------------------------------------------------------------
# Fallback behavior. The first test always runs (unconditional on the
# optional API's existence): it guards the baseline three-independent-call
# path every KDA layer still uses today, which is exactly what a real
# integration must fall back to. The second test locks down the fallback
# CONTRACT with a synthetic always-failing grouped_fn, so it is meaningful
# and always runs whether or not the real optional API exists yet.
# ---------------------------------------------------------------------------


def test_baseline_three_call_kda_step_produces_finite_correctly_shaped_output():
    rng = np.random.default_rng(60000)
    for quantize in (False, True):
        weights = _make_full_kda_weights(rng, quantize=quantize)
        state = kda.KDAState.zeros()
        hidden = _random_hidden(60001)
        output, next_state = kda.kda_step(hidden, weights, state)
        mx.eval(
            output,
            next_state.recurrent,
            next_state.q_conv,
            next_state.k_conv,
            next_state.v_conv,
        )
        output_np = np.asarray(output)
        assert output_np.shape == (HIDDEN_SIZE,)
        assert np.isfinite(output_np).all()
        assert np.isfinite(np.asarray(next_state.recurrent)).all()


def test_local_grouped_or_fallback_wrapper_recovers_from_grouped_failure():
    """Locks down the fallback contract a real integration must follow: if
    the grouped/fused call raises, the caller must recover by falling back
    to the three independent per-projection calls and must still produce
    the exact reference result."""
    rng = np.random.default_rng(70000)
    weights = _make_qkv_weights(rng, quantize=True)
    hidden = _random_hidden(70001)
    ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)

    def _always_failing_grouped(_hidden, _weights):
        raise RuntimeError("synthetic grouped-path failure for fallback test")

    def _grouped_or_fallback(hidden, weights, grouped_fn):
        try:
            return _invoke_grouped(grouped_fn, hidden, weights)
        except Exception:
            return _reference_qkv(hidden, weights)

    q, k, v = _grouped_or_fallback(hidden, weights, _always_failing_grouped)
    mx.eval(q, k, v)
    np.testing.assert_array_equal(np.asarray(q), np.asarray(ref_q))
    np.testing.assert_array_equal(np.asarray(k), np.asarray(ref_k))
    np.testing.assert_array_equal(np.asarray(v), np.asarray(ref_v))


# ---------------------------------------------------------------------------
# Discovery smoke test: documents current status without failing the suite.
# ---------------------------------------------------------------------------


def test_report_whether_a_grouped_qkv_api_currently_exists(capsys):
    """Not a correctness check -- just makes the suite's current activation
    status visible in plain pytest -s output, since every other test in this
    file silently skips when the optional API is absent."""
    name, fn = _discover_grouped_qkv()
    if fn is None:
        print(
            "grouped/fused KDA Q/K/V API: NOT PRESENT "
            f"(tried {', '.join(_CANDIDATE_ATTR_NAMES)}) -- "
            "all gated tests in this file are skipping."
        )
    else:
        print(f"grouped/fused KDA Q/K/V API: PRESENT as kda.{name} -- gated tests are active.")


# ---------------------------------------------------------------------------
# Direct production-API coverage: kda_step's own grouped_qkv=True/False
# toggle (the actual wiring benchmark_multilayer.run_layer threads through),
# not just the test-local _kda_step_with_grouped mirror above.
# ---------------------------------------------------------------------------


def _kda_step_supports_grouped_flag() -> bool:
    try:
        return "grouped_qkv" in inspect.signature(kda.kda_step).parameters
    except (TypeError, ValueError):
        return False


def _require_kda_step_grouped_flag() -> None:
    if not _kda_step_supports_grouped_flag():
        pytest.skip("kda.kda_step has no grouped_qkv parameter yet")


@pytest.mark.parametrize("quantize", [False, True])
def test_kda_step_grouped_qkv_flag_matches_default_over_recurrent_steps(quantize):
    """Exercises the real production toggle end to end: kda.kda_step(...,
    grouped_qkv=True) must reproduce grouped_qkv=False's output and every
    KDAState field exactly, across several recurrent steps.

    quantize=True gives every projection a resident (quantized, scales,
    biases, bits, group_size, mode) tuple AND a real "qkv_group"
    GroupedQuantizedWeight, so grouped_qkv=True actually engages the batched
    mx.quantized_matmul path inside kda.grouped_kda_qkv. quantize=False has
    no "qkv_group" key at all, so grouped_qkv=True silently takes kda_step's
    own inline fallback (the same three independent calls as
    grouped_qkv=False) -- both must be lossless, which is exactly the
    fallback contract this whole feature depends on.
    """
    _require_kda_step_grouped_flag()
    rng = np.random.default_rng(80000 + int(quantize))
    weights = _make_full_kda_weights(rng, quantize=quantize)

    default_state = kda.KDAState.zeros()
    grouped_state = kda.KDAState.zeros()
    for step in range(4):
        hidden = _random_hidden(81000 + step)
        default_output, default_state = kda.kda_step(
            hidden, weights, default_state, grouped_qkv=False
        )
        grouped_output, grouped_state = kda.kda_step(
            hidden, weights, grouped_state, grouped_qkv=True
        )
        mx.eval(default_output, grouped_output)
        np.testing.assert_array_equal(
            np.asarray(default_output),
            np.asarray(grouped_output),
            err_msg=f"kda_step(grouped_qkv=True) output diverged at step {step} (quantize={quantize})",
        )
        for field in ("recurrent", "q_conv", "k_conv", "v_conv"):
            default_value = getattr(default_state, field)
            grouped_value = getattr(grouped_state, field)
            mx.eval(default_value, grouped_value)
            np.testing.assert_array_equal(
                np.asarray(default_value),
                np.asarray(grouped_value),
                err_msg=(
                    f"KDAState.{field} diverged at step {step} under "
                    f"grouped_qkv=True (quantize={quantize})"
                ),
            )


def test_kda_step_profiled_grouped_qkv_flag_matches_default():
    """kda_step_profiled has its own grouped_qkv branch (a separate
    "grouped_qkv_projection_ms" diagnostic barrier instead of three
    per-projection barriers) -- check it independently since it duplicates
    kda_step's dispatch rather than calling kda_step internally."""
    if not hasattr(kda, "kda_step_profiled"):
        pytest.skip("kda.kda_step_profiled not present")
    try:
        supports_flag = "grouped_qkv" in inspect.signature(kda.kda_step_profiled).parameters
    except (TypeError, ValueError):
        supports_flag = False
    if not supports_flag:
        pytest.skip("kda.kda_step_profiled has no grouped_qkv parameter yet")

    rng = np.random.default_rng(82000)
    weights = _make_full_kda_weights(rng, quantize=True)
    default_state = kda.KDAState.zeros()
    grouped_state = kda.KDAState.zeros()
    hidden = _random_hidden(82001)

    default_output, default_state, default_profile = kda.kda_step_profiled(
        hidden, weights, default_state, grouped_qkv=False
    )
    grouped_output, grouped_state, grouped_profile = kda.kda_step_profiled(
        hidden, weights, grouped_state, grouped_qkv=True
    )
    mx.eval(default_output, grouped_output)
    np.testing.assert_array_equal(np.asarray(default_output), np.asarray(grouped_output))
    assert "grouped_qkv_projection_ms" in grouped_profile, (
        "kda_step_profiled(grouped_qkv=True) did not record a distinct "
        f"grouped-projection diagnostic barrier; got keys {sorted(grouped_profile)}"
    )
    assert any(
        key in default_profile for key in ("q_projection_ms", "k_projection_ms", "v_projection_ms")
    ), "kda_step_profiled(grouped_qkv=False) should still record per-projection barriers"


# ---------------------------------------------------------------------------
# Direct quantized_linear-level coverage: GroupedQuantizedWeight,
# group_quantized_weights, and grouped_linear -- the primitives
# kda.grouped_kda_qkv is built on.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [101, 102, 103])
def test_group_quantized_weights_members_match_the_individually_quantized_tuples(seed):
    if not hasattr(quantized_linear, "group_quantized_weights"):
        pytest.skip("quantized_linear.group_quantized_weights not present yet")
    rng = np.random.default_rng(seed)
    weights = _make_qkv_weights(rng, quantize=True)
    group = weights["qkv_group"]
    assert isinstance(group, GroupedQuantizedWeight)
    assert len(group) == 3
    for index, key in enumerate(("q_proj", "k_proj", "v_proj")):
        member = group.member(index)
        reference = weights[key]
        for member_component, reference_component in zip(member[:3], reference[:3]):
            np.testing.assert_array_equal(
                np.asarray(member_component), np.asarray(reference_component)
            )
        assert member[3:] == reference[3:], (
            f"member metadata (bits, group_size, mode) diverged for {key}"
        )


@pytest.mark.parametrize("seed", [201, 202, 203])
def test_grouped_linear_batched_path_matches_individual_quantized_matmul_calls(seed):
    if not hasattr(quantized_linear, "grouped_linear"):
        pytest.skip("quantized_linear.grouped_linear not present yet")
    rng = np.random.default_rng(seed)
    weights = _make_qkv_weights(rng, quantize=True)
    group = weights["qkv_group"]
    for input_index in range(3):
        hidden = _random_hidden(seed * 100 + input_index)
        outputs = grouped_linear(hidden, group)
        assert len(outputs) == 3
        for index, key in enumerate(("q_proj", "k_proj", "v_proj")):
            reference = _quantized_linear(hidden, weights[key])
            mx.eval(outputs[index], reference)
            np.testing.assert_array_equal(
                np.asarray(outputs[index]),
                np.asarray(reference),
                err_msg=f"grouped_linear batched output diverged for {key}",
            )


def test_grouped_linear_fallback_on_plain_sequence_matches_individual_calls():
    """grouped_linear's non-GroupedQuantizedWeight branch (a plain sequence
    of weights, not stacked) must be an exact per-item fallback -- this is
    the same shape of fallback kda.grouped_kda_qkv relies on whenever
    "qkv_group" isn't a real GroupedQuantizedWeight."""
    if not hasattr(quantized_linear, "grouped_linear"):
        pytest.skip("quantized_linear.grouped_linear not present yet")
    rng = np.random.default_rng(20260740)
    weights = _make_qkv_weights(rng, quantize=False)
    hidden = _random_hidden(20260741)
    plain_sequence = [weights["q_proj"], weights["k_proj"], weights["v_proj"]]
    outputs = grouped_linear(hidden, plain_sequence)
    ref_q, ref_k, ref_v = _reference_qkv(hidden, weights)
    mx.eval(*outputs)
    np.testing.assert_array_equal(np.asarray(outputs[0]), np.asarray(ref_q))
    np.testing.assert_array_equal(np.asarray(outputs[1]), np.asarray(ref_k))
    np.testing.assert_array_equal(np.asarray(outputs[2]), np.asarray(ref_v))


def test_group_quantized_weights_rejects_mismatched_group_size():
    if not hasattr(quantized_linear, "group_quantized_weights"):
        pytest.skip("quantized_linear.group_quantized_weights not present yet")
    rng = np.random.default_rng(20260742)
    base = _dense(rng, PROJECTION, HIDDEN_SIZE)
    q64, s64, b64 = mx.quantize(base, group_size=64, bits=8, mode="affine")
    mx.eval(q64, s64, b64)
    q32, s32, b32 = mx.quantize(base, group_size=32, bits=8, mode="affine")
    mx.eval(q32, s32, b32)
    with pytest.raises(ValueError):
        group_quantized_weights(
            [(q64, s64, b64, 8, 64, "affine"), (q32, s32, b32, 8, 32, "affine")]
        )


def test_group_quantized_weights_rejects_mismatched_shapes():
    if not hasattr(quantized_linear, "group_quantized_weights"):
        pytest.skip("quantized_linear.group_quantized_weights not present yet")
    rng = np.random.default_rng(20260743)
    small = _dense(rng, PROJECTION, HIDDEN_SIZE)
    large = _dense(rng, PROJECTION, HIDDEN_SIZE * 2)
    q_small, s_small, b_small = mx.quantize(small, group_size=64, bits=8, mode="affine")
    q_large, s_large, b_large = mx.quantize(large, group_size=64, bits=8, mode="affine")
    mx.eval(q_small, s_small, b_small, q_large, s_large, b_large)
    with pytest.raises(ValueError):
        group_quantized_weights(
            [
                (q_small, s_small, b_small, 8, 64, "affine"),
                (q_large, s_large, b_large, 8, 64, "affine"),
            ]
        )


# ---------------------------------------------------------------------------
# resident_weights.py integration: ResidentWeightCache(group_kda_qkv=True)
# end to end, without needing the real 1.42 TiB checkpoint on disk. The
# private _disk_load_attention hook is monkeypatched (and always restored)
# to return small synthetic dense KDA weights using real production tensor-
# name suffixes, so this exercises the real grouping/get_attention wiring,
# not a reimplementation of it. Deliberately does NOT probe for a specific
# private method name (it has already been renamed once in this shared
# workspace, e.g. _group_kda_qkv_weights -> _store_grouped_kda_qkv) --
# only the public group_kda_qkv constructor kwarg and get_attention's
# observable "qkv_group" output are load-bearing here.
# ---------------------------------------------------------------------------


def test_resident_weight_cache_groups_kda_qkv_end_to_end_without_real_checkpoint():
    try:
        inspect.signature(resident_weights.ResidentWeightCache.__init__).bind_partial(
            group_kda_qkv=True
        )
    except TypeError:
        pytest.skip("ResidentWeightCache.__init__ has no group_kda_qkv parameter yet")

    rng = np.random.default_rng(90000)
    hidden_size = HIDDEN_SIZE

    def _fake_disk_load_attention(_shard, _layer_prefix):
        return "kda", {
            "q_proj": _dense(rng, PROJECTION, hidden_size),
            "k_proj": _dense(rng, PROJECTION, hidden_size),
            "v_proj": _dense(rng, PROJECTION, hidden_size),
            "g_proj": _dense(rng, PROJECTION, hidden_size),
            "f_a_proj": _dense(rng, DECAY_RANK, hidden_size),
            "f_b_proj": _dense(rng, PROJECTION, DECAY_RANK),
            "b_proj": _dense(rng, HEADS, hidden_size),
            "o_proj": _dense(rng, hidden_size, PROJECTION),
            "q_conv1d": mx.zeros((PROJECTION, 1, CONV_KERNEL), dtype=mx.float32),
            "k_conv1d": mx.zeros((PROJECTION, 1, CONV_KERNEL), dtype=mx.float32),
            "v_conv1d": mx.zeros((PROJECTION, 1, CONV_KERNEL), dtype=mx.float32),
            "A_log": mx.zeros(128, dtype=mx.float32),
            "dt_bias": mx.zeros(PROJECTION, dtype=mx.float32),
            "o_norm": mx.ones(HEAD_DIM, dtype=mx.float32),
        }

    real_disk_load_attention = resident_weights._disk_load_attention
    resident_weights._disk_load_attention = _fake_disk_load_attention
    try:
        cache = resident_weights.ResidentWeightCache(group_kda_qkv=True)
        sentinel_shard = object()  # unused by get_attention while patched above
        layer_prefix = "language_model.model.layers.1"

        kind, first_arrays = cache.get_attention(sentinel_shard, layer_prefix)
        assert kind == "kda"
        assert isinstance(first_arrays.get("qkv_group"), GroupedQuantizedWeight), (
            "ResidentWeightCache(group_kda_qkv=True) did not attach a real "
            "qkv_group on first (miss-path) load"
        )

        hidden = _random_hidden(90001, hidden_size)
        first_q = _quantized_linear(hidden, first_arrays["q_proj"])
        grouped_q, grouped_k, grouped_v = kda.grouped_kda_qkv(hidden, first_arrays)
        first_k = _quantized_linear(hidden, first_arrays["k_proj"])
        first_v = _quantized_linear(hidden, first_arrays["v_proj"])
        mx.eval(first_q, first_k, first_v, grouped_q, grouped_k, grouped_v)
        np.testing.assert_array_equal(np.asarray(first_q), np.asarray(grouped_q))
        np.testing.assert_array_equal(np.asarray(first_k), np.asarray(grouped_k))
        np.testing.assert_array_equal(np.asarray(first_v), np.asarray(grouped_v))

        # A second get_attention call for the SAME layer prefix must be a
        # cache HIT (no second _disk_load_attention call) and must still
        # carry a real qkv_group whose members match the first load exactly.
        _kind2, second_arrays = cache.get_attention(sentinel_shard, layer_prefix)
        assert isinstance(second_arrays.get("qkv_group"), GroupedQuantizedWeight), (
            "cache-hit path lost the qkv_group attached on the miss path"
        )
        for key in ("q_proj", "k_proj", "v_proj"):
            first_tuple = first_arrays[key]
            second_tuple = second_arrays[key]
            for first_component, second_component in zip(first_tuple[:3], second_tuple[:3]):
                np.testing.assert_array_equal(
                    np.asarray(first_component), np.asarray(second_component)
                )
    finally:
        resident_weights._disk_load_attention = real_disk_load_attention
