import pytest

from exact_window import (
    ExactWindowMismatch,
    ExactWindowResult,
    assert_exact_window,
    layer_major_exact,
    token_major_reference,
)


def _fake_step(layer, position, hidden, state):
    # State affects output and hidden affects state, so losing either dependency
    # is observable. Integer arithmetic makes equality genuinely exact.
    output = hidden * 11 + state * 7 + layer * 3 + position
    next_state = state * 5 + hidden * 2 + position + layer
    return output, next_state


def _equal(left, right):
    return left == right


@pytest.mark.parametrize("window_length", [1, 2, 4, 8])
@pytest.mark.parametrize("layer_count", [1, 3])
def test_layer_major_is_exactly_token_major(window_length, layer_count):
    inputs = tuple(range(10, 10 + window_length))
    states = tuple(100 + layer for layer in range(layer_count))

    reference = token_major_reference(inputs, states, _fake_step)
    candidate = layer_major_exact(inputs, states, _fake_step)

    assert_exact_window(reference, candidate, equal=_equal)
    assert candidate.outputs == reference.outputs
    assert candidate.layer_states == reference.layer_states


def test_layer_major_threads_each_layers_state_in_position_order():
    calls = []

    def recording_step(layer, position, hidden, state):
        calls.append((layer, position, state))
        return hidden, state + position + 1

    result = layer_major_exact((4, 5, 6), (10, 20), recording_step)

    assert calls == [
        (0, 0, 10),
        (0, 1, 11),
        (0, 2, 13),
        (1, 0, 20),
        (1, 1, 21),
        (1, 2, 23),
    ]
    assert result.layer_states == (16, 26)


def test_exact_check_catches_position_reordering():
    reference = token_major_reference((2, 3, 5), (7, 11), _fake_step)
    reordered = ExactWindowResult(
        outputs=(reference.outputs[1], reference.outputs[0], reference.outputs[2]),
        layer_states=reference.layer_states,
        telemetry=reference.telemetry,
    )

    with pytest.raises(ExactWindowMismatch, match="output mismatch at position 0"):
        assert_exact_window(reference, reordered, equal=_equal)


def test_exact_check_catches_recurrent_state_mishandling():
    reference = token_major_reference((2, 3, 5), (7, 11), _fake_step)
    corrupted = ExactWindowResult(
        outputs=reference.outputs,
        layer_states=(reference.layer_states[0] + 1, reference.layer_states[1]),
        telemetry=reference.telemetry,
    )

    with pytest.raises(ExactWindowMismatch, match="state mismatch at layer 0"):
        assert_exact_window(reference, corrupted, equal=_equal)


def test_telemetry_reports_only_work_that_scaffold_actually_does():
    result = layer_major_exact((1, 2, 3, 4), (10, 20, 30), _fake_step)
    telemetry = result.telemetry

    assert telemetry.schedule == "layer_major_exact"
    assert telemetry.window_length == 4
    assert telemetry.layer_count == 3
    assert telemetry.single_position_layer_calls == 12
    assert telemetry.recurrent_steps == 12
    assert telemetry.grouped_positions is False
    assert telemetry.fused_recurrence is False


@pytest.mark.parametrize(
    ("inputs", "states", "message"),
    [
        ((), (1,), "at least one position"),
        ((1,), (), "at least one layer"),
    ],
)
def test_empty_windows_or_models_are_rejected(inputs, states, message):
    with pytest.raises(ValueError, match=message):
        layer_major_exact(inputs, states, _fake_step)
