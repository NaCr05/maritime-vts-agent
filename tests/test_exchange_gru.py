"""Synthetic GRU checks independent of the AIS datasets and benchmark locks."""
import numpy as np
import pytest

from src.agent_rl.exchange import gru


def _reference(p, x, y, binary):
    """Independent forward equations with separate input projections."""
    width = p["out"].shape[0]
    xz, xr, xc = np.split(p["x"], 3, axis=1)
    bz, br, bc = np.split(p["bias"], 3)
    uz, ur = np.split(p["gates"], 2, axis=1)
    state = np.zeros((len(x), width))
    for frame in x.transpose(1, 0, 2):
        z = 1 / (1 + np.exp(-(frame @ xz + state @ uz + bz)))
        r = 1 / (1 + np.exp(-(frame @ xr + state @ ur + br)))
        candidate = np.tanh(frame @ xc + (state * r) @ p["candidate"] + bc)
        state = state + (1 - z) * (candidate - state)
    out = state @ p["out"] + p["offset"]
    if binary:
        prob = 1 / (1 + np.exp(-out))
        return -np.mean(y * np.log(prob) + (1 - y) * np.log1p(-prob))
    return np.mean((out - y) ** 2)


@pytest.mark.parametrize("binary", [False, True])
def test_all_parameters_match_central_differences(binary):
    rng = np.random.default_rng(790)
    x = rng.normal(size=(3, 4, 2))
    y = rng.uniform(size=(3, 2))
    p = gru._init(2, 2, 2, rng)
    loss, grad = gru._loss_and_grad(p, x, y, binary)
    assert loss == pytest.approx(_reference(p, x, y, binary), abs=1e-13)
    assert p.keys() == grad.keys()
    eps = 1e-5
    for key, a in p.items():
        numerical = np.empty_like(a)
        for index in np.ndindex(a.shape):
            original = a[index]
            a[index] = original + eps
            plus = _reference(p, x, y, binary)
            a[index] = original - eps
            minus = _reference(p, x, y, binary)
            a[index] = original
            numerical[index] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(grad[key], numerical, atol=2e-9, rtol=2e-6, err_msg=key)


def test_first_tick_memory_on_identical_unseen_suffixes():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(512, 6, 3))
    x[:, 0, 0] = rng.choice([-1, 1], len(x))
    x[:, 1:, 0] = 0
    model = gru.fit(x, x[:, 0, :1] > 0, 42, hidden=8, binary=True)
    # Exact matched pairs with only the first bit flipped.
    test = rng.normal(size=(64, 6, 3))
    test[:, :, 0] = 0
    pairs = np.concatenate([test, test])
    pairs[:64, 0, 0], pairs[64:, 0, 0] = -1, 1
    prob = model.predict(pairs)
    assert prob.shape == (128, 1) and np.all((0 <= prob) & (prob <= 1))
    assert prob[:64].mean() < .1 and prob[64:].mean() > .9


def test_multioutput_regression_generalizes_and_matches_streaming():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(640, 6, 3)).astype(np.float32)
    x[:, 0, 0] = rng.choice([-1, 1], len(x))
    x[:, 1:, 0] = 0
    y = np.column_stack([x[:, 0, 0], .4 * x[:, -1, 1] + .2 * x[:, 0, 0]])
    model = gru.fit(x[:512], y[:512], seed=42, epochs=14, hidden=8)
    test = x[512:]
    pred = model.predict(test)
    assert pred.shape == (128, 2) and pred.dtype == np.float64
    assert np.all(np.mean((pred - y[512:]) ** 2, axis=0) < .05)
    h = np.zeros((len(test), model.hidden))
    for t in range(test.shape[1]):
        h = model.step(test[:, t], h)
        assert h.dtype == np.float64 and h.shape == (128, 8)
        np.testing.assert_allclose(model.readout(h), model.predict(test[:, :t + 1]), atol=1e-13)
    np.testing.assert_allclose(model.predict(test[:1]), pred[:1], atol=1e-13)


def test_training_is_seeded_and_does_not_mutate_input():
    rng = np.random.default_rng(66)
    x, y = rng.normal(size=(81, 4, 2)), rng.uniform(size=(81, 2))
    x.flags.writeable = y.flags.writeable = False
    a = gru.fit(x, y, seed=4, epochs=2)
    b = gru.fit(x, y, seed=4, epochs=2)
    c = gru.fit(x, y, seed=5, epochs=2)
    assert a.digest == b.digest != c.digest and len(a.digest) == 64
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
    assert all(v.dtype == np.float64 and not v.flags.writeable for v in a._p.values())


def test_large_gradient_and_extreme_logits_remain_finite():
    x = np.full((12, 3, 2), 1e4)
    model = gru.fit(x, np.full((12, 1), 1e10), 123, epochs=3)
    assert np.isfinite(model.predict(x)).all()
    p = gru._init(2, 3, 2, np.random.default_rng(42))
    p["offset"][:] = [-1e4, 1e4]
    with np.errstate(over="raise", invalid="raise"):
        loss, grad = gru._loss_and_grad(p, x, np.tile([1., 0.], (12, 1)), True)
    assert np.isfinite(loss) and all(np.isfinite(g).all() for g in grad.values())


def test_invalid_training_and_inference_inputs():
    x, y = np.ones((3, 2, 4)), np.ones((3, 1))
    for features, targets in ((x[0], y), (x, y[:, 0]), (x, y[:-1]), (x[:, :0], y),
                              (x[:0], y[:0]), (x, y[:, :0]), (x * np.nan, y), (x, y * np.inf)):
        with pytest.raises(ValueError):
            gru.fit(features, targets, 1)
    for kwargs in (dict(hidden=0), dict(epochs=True), dict(epochs=.5), dict(binary="false")):
        with pytest.raises(ValueError):
            gru.fit(x, y, 1, **kwargs)
    with pytest.raises(ValueError):
        gru.fit(x, -y, 1, binary=True)
    with pytest.raises(ValueError):
        gru.fit(x, y, -1)
    model = gru.fit(x, y, 1, epochs=1)
    with pytest.raises(ValueError):
        model.predict(x[:, :, :-1])
    with pytest.raises(ValueError):
        model.step(x[:, 0], np.zeros((1, model.hidden)))
    with pytest.raises(ValueError):
        model.readout(np.zeros((3, model.hidden + 1)))
