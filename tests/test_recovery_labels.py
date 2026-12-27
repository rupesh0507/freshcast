from __future__ import annotations

import numpy as np

from freshcast.recovery.labels import low_confidence


def test_low_confidence_labels() -> None:
    cat = np.array([5, 17, 4, 22])
    first = np.array([0, 15, 14, 3])  # hour indices: 15 = 20:00
    day = np.array([20, 20, 13, 14])
    out = low_confidence(cat, first, day)
    assert out["category"].tolist() == [True, False, False, True]  # 17 has < 300 cases
    assert out["late_stockout"].tolist() == [False, True, False, False]
    assert out["short_history"].tolist() == [False, False, True, False]
    assert out["any"].tolist() == [True, True, True, True]
