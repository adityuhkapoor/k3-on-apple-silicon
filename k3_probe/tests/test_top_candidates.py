import numpy as np
import mlx.core as mx

from generate_token import top_candidates, top_n_order_exact


def test_partial_top_n_matches_full_argsort_for_unique_values():
    values = np.random.default_rng(20260728).standard_normal(10_000)
    for n in (1, 5, 16, 100):
        np.testing.assert_array_equal(
            top_n_order_exact(values, n), np.argsort(-values)[:n]
        )


def test_partial_top_n_falls_back_to_historical_tie_order():
    for values in (
        np.array([3.0, 3.0, 2.0, 1.0]),
        np.ones(20),
        np.array([5.0, 4.0, 3.0, 2.0, 2.0, 1.0]),
    ):
        for n in range(1, values.size + 1):
            np.testing.assert_array_equal(
                top_n_order_exact(values, n), np.argsort(-values)[:n]
            )


def test_top_candidate_probabilities_match_full_softmax_exactly():
    class Tokenizer:
        @staticmethod
        def decode(token_ids):
            return str(token_ids[0])

    logits = np.random.default_rng(7).standard_normal(10_000).astype(np.float32)
    expected = np.exp(logits.astype(np.float64) - logits.max())
    expected /= expected.sum()
    candidates = top_candidates(mx.array(logits), Tokenizer(), 5)
    for candidate in candidates:
        assert candidate["probability"] == expected[candidate["token_id"]]
