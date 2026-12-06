import numpy as np

from src.model import build_cnn


def test_build_cnn_shapes():
    X = np.random.rand(8, 47, 1).astype("float32")
    model = build_cnn(47)
    assert model.input_shape == (None, 47, 1)
    assert model.predict(X, verbose=0).shape == (8, 1)


def test_build_cnn_small_feature_count():
    model = build_cnn(10)
    assert model.predict(np.random.rand(2, 10, 1).astype("float32"), verbose=0).shape == (2, 1)
