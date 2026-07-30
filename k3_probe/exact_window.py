"""Schedule-only scaffold for exact multi-position verification.

This module deliberately knows nothing about K3 numerics.  Callers inject one
single-position layer step, making the scheduling invariant independently
testable before it is connected to the warm runtime.
"""

from dataclasses import dataclass
from typing import Any, Callable, Sequence


LayerStep = Callable[[int, int, Any, Any], tuple[Any, Any]]


@dataclass(frozen=True)
class ExactWindowTelemetry:
    schedule: str
    window_length: int
    layer_count: int
    single_position_layer_calls: int
    recurrent_steps: int
    grouped_positions: bool = False
    fused_recurrence: bool = False


@dataclass(frozen=True)
class ExactWindowResult:
    outputs: tuple[Any, ...]
    layer_states: tuple[Any, ...]
    telemetry: ExactWindowTelemetry


class ExactWindowMismatch(AssertionError):
    """Raised when a candidate changes a protected output or state."""


def _validate(inputs: Sequence[Any], layer_states: Sequence[Any]) -> None:
    if not inputs:
        raise ValueError("an exact window must contain at least one position")
    if not layer_states:
        raise ValueError("an exact window must contain at least one layer")


def token_major_reference(
    inputs: Sequence[Any],
    layer_states: Sequence[Any],
    step: LayerStep,
) -> ExactWindowResult:
    """Run the unambiguous autoregressive reference schedule."""
    _validate(inputs, layer_states)
    states = list(layer_states)
    outputs = []
    calls = 0
    for position, initial_hidden in enumerate(inputs):
        hidden = initial_hidden
        for layer in range(len(states)):
            hidden, states[layer] = step(layer, position, hidden, states[layer])
            calls += 1
        outputs.append(hidden)
    return ExactWindowResult(
        outputs=tuple(outputs),
        layer_states=tuple(states),
        telemetry=ExactWindowTelemetry(
            schedule="token_major_reference",
            window_length=len(inputs),
            layer_count=len(states),
            single_position_layer_calls=calls,
            recurrent_steps=calls,
        ),
    )


def layer_major_exact(
    inputs: Sequence[Any],
    layer_states: Sequence[Any],
    step: LayerStep,
) -> ExactWindowResult:
    """Transpose only the layer/position loops, preserving position order.

    Recurrence remains strictly sequential within every layer.  This scaffold
    therefore makes no claim of grouped execution or fused recurrence.
    """
    _validate(inputs, layer_states)
    states = list(layer_states)
    hidden_by_position = list(inputs)
    calls = 0
    for layer in range(len(states)):
        state = states[layer]
        for position in range(len(hidden_by_position)):
            hidden_by_position[position], state = step(
                layer, position, hidden_by_position[position], state
            )
            calls += 1
        states[layer] = state
    return ExactWindowResult(
        outputs=tuple(hidden_by_position),
        layer_states=tuple(states),
        telemetry=ExactWindowTelemetry(
            schedule="layer_major_exact",
            window_length=len(inputs),
            layer_count=len(states),
            single_position_layer_calls=calls,
            recurrent_steps=calls,
        ),
    )


def assert_exact_window(
    reference: ExactWindowResult,
    candidate: ExactWindowResult,
    *,
    equal: Callable[[Any, Any], bool],
) -> None:
    """Fail closed on the first protected output or recurrent-state mismatch."""
    if len(reference.outputs) != len(candidate.outputs):
        raise ExactWindowMismatch("output count differs")
    if len(reference.layer_states) != len(candidate.layer_states):
        raise ExactWindowMismatch("layer state count differs")
    for position, (expected, actual) in enumerate(
        zip(reference.outputs, candidate.outputs)
    ):
        if not equal(expected, actual):
            raise ExactWindowMismatch(f"output mismatch at position {position}")
    for layer, (expected, actual) in enumerate(
        zip(reference.layer_states, candidate.layer_states)
    ):
        if not equal(expected, actual):
            raise ExactWindowMismatch(f"recurrent state mismatch at layer {layer}")
