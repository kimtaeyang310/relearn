from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project/scripts"))


def test_roc_operating_points_keep_attainable_thresholds():
    pytest.importorskip("sklearn")
    from report_metrics import binary_metrics

    labels = np.tile([1, 0], 200)
    scores = np.repeat(np.arange(200, 0, -1), 2)
    metrics = binary_metrics(labels, scores)
    assert metrics["Recall at FPR ≤ 1%"] == pytest.approx(.01)
    assert metrics["FPR at Recall ≥ 95%"] == pytest.approx(.95)


@pytest.mark.parametrize("detected", [True, False])
def test_detection_pr_curve_includes_missed_classes(detected):
    pytest.importorskip("ultralytics")
    pytest.importorskip("sklearn")
    from detection_report import summarize_ap

    # Two target classes. At most one class has a single, correct prediction.
    count = int(detected)
    row = {"labels": np.array([0, 1]), "matches": np.ones((count, 10), dtype=bool),
           "confidence": np.full(count, .8), "predictions": np.zeros((count, 6))}
    _, _, _, (recall, precision, _) = summarize_ap([row])
    np.testing.assert_allclose(recall, np.linspace(0, 1, 1000))
    np.testing.assert_allclose(precision[:-1], .5 if detected else 0.)
