import numpy as np

from depth_assignment.failure_detector import binary_metrics, roc_auc, select_f1_threshold


def test_failure_detector_metrics() -> None:
    labels = np.array([False, False, True, True])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(labels, scores) == 1.0
    threshold, metrics = select_f1_threshold(labels, scores)
    assert threshold == 0.8
    assert metrics["f1"] == 1.0
    assert binary_metrics(labels, scores, threshold)["accuracy"] == 1.0

