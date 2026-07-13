import numpy as np

from depth_assignment.metrics import evaluate_relative_depth, prediction_consistency


def test_evaluate_relative_depth_perfect_affine_prediction() -> None:
    ground_truth = np.linspace(0.8, 8.0, 400, dtype=np.float32).reshape(20, 20)
    inverse_depth = 1.0 / ground_truth
    prediction = inverse_depth * 3.0 + 7.0
    mask = np.ones_like(ground_truth, dtype=bool)

    metrics = evaluate_relative_depth(prediction, ground_truth, mask, seed=3)
    assert metrics["spearman"] > 0.999
    assert metrics["ordinal_accuracy"] == 1.0
    assert metrics["aligned_inverse_nmae"] < 1e-5
    assert metrics["aligned_abs_rel"] < 1e-4


def test_prediction_consistency_is_affine_invariant() -> None:
    reference = np.linspace(1.0, 5.0, 400, dtype=np.float32).reshape(20, 20)
    candidate = reference * 2.0 - 4.0
    metrics = prediction_consistency(reference, candidate)
    assert metrics["consistency_spearman"] > 0.999
    assert metrics["consistency_nmae"] < 1e-6

