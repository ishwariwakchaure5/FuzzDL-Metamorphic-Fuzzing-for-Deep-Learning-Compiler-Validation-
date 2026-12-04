import numpy as np
import pytest

from backend.detector import DivergenceDetector


def test_same_outputs_pass():
    a = {"y": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    passed, delta = DivergenceDetector.compare(a, a, threshold=1e-4)
    assert passed
    assert delta == 0.0


def test_small_change_passes_big_change_fails():
    a = {"y": np.array([1.0, 2.0], dtype=np.float32)}
    small = {"y": np.array([1.0, 2.00001], dtype=np.float32)}
    big = {"y": np.array([1.0, 2.5], dtype=np.float32)}
    assert DivergenceDetector.compare(a, small, threshold=1e-4)[0]
    assert not DivergenceDetector.compare(a, big, threshold=1e-4)[0]


def test_nan_is_a_failure():
    a = {"y": np.array([1.0], dtype=np.float32)}
    b = {"y": np.array([np.nan], dtype=np.float32)}
    passed, _ = DivergenceDetector.compare(a, b)
    assert not passed


def test_different_output_names_raise():
    a = {"y": np.zeros(2)}
    b = {"z": np.zeros(2)}
    with pytest.raises(ValueError):
        DivergenceDetector.compare(a, b)


def test_different_shapes_raise():
    a = {"y": np.zeros(2)}
    b = {"y": np.zeros(3)}
    with pytest.raises(ValueError):
        DivergenceDetector.compare(a, b)
