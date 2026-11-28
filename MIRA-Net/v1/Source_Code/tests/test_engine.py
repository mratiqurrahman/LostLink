import numpy as np

from mira_net.engine import AdamW, MiraNetwork, NetworkSpec, weighted_bce_with_logits

SIGNS = (1, 0, 0, 1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 1, 0)


def make_spec(monotone, activations, dropout=0.0, hidden=(8, 5)):
    return NetworkSpec(
        n_scalar=len(SIGNS),
        n_categories=6,
        embedding_dim=3,
        hidden=hidden,
        activations=activations,
        dropout=dropout,
        dropout_after=0,
        monotone=monotone,
        signs=SIGNS,
    )


def random_batch(rng, count=24):
    scalars = rng.normal(size=(count, len(SIGNS)))
    categories = rng.integers(0, 6, size=count)
    targets = rng.integers(0, 2, size=count).astype(np.float64)
    weights = rng.uniform(0.5, 1.5, size=count)
    return scalars, categories, targets, weights


def loss_value(network, scalars, categories, targets, weights):
    logits = network.predict_logits(scalars, categories)
    loss, _ = weighted_bce_with_logits(logits, targets, weights)
    return loss


def check_gradients(spec, seed):
    rng = np.random.default_rng(seed)
    network = MiraNetwork(spec, seed=seed, output_bias=0.3)
    for key in network.params:
        network.params[key] = network.params[key] + rng.normal(0.0, 0.05, size=network.params[key].shape)
    scalars, categories, targets, weights = random_batch(rng)
    logits, cache = network.forward(scalars, categories, train=False)
    _, dlogits = weighted_bce_with_logits(logits, targets, weights)
    grads = network.backward(cache, dlogits)
    epsilon = 1e-5
    worst = 0.0
    for key, grad in grads.items():
        flat = network.params[key].reshape(-1)
        indices = rng.choice(flat.size, size=min(10, flat.size), replace=False)
        for index in indices:
            saved = flat[index]
            flat[index] = saved + epsilon
            plus = loss_value(network, scalars, categories, targets, weights)
            flat[index] = saved - epsilon
            minus = loss_value(network, scalars, categories, targets, weights)
            flat[index] = saved
            numeric = (plus - minus) / (2.0 * epsilon)
            analytic = grad.reshape(-1)[index]
            error = abs(numeric - analytic) / (1e-8 + 1e-5 * max(abs(numeric), abs(analytic)))
            worst = max(worst, error)
    return worst


def test_gradients_gelu_network():
    worst = check_gradients(make_spec(False, ("gelu", "gelu")), 1)
    assert worst < 1.0, worst


def test_gradients_document_layout():
    worst = check_gradients(make_spec(False, ("gelu", "none")), 2)
    assert worst < 1.0, worst


def test_gradients_monotone_network():
    worst = check_gradients(make_spec(True, ("elu", "elu")), 3)
    assert worst < 1.0, worst


def test_gradients_monotone_softplus_network():
    worst = check_gradients(make_spec(True, ("softplus", "tanh"), hidden=(6, 4)), 4)
    assert worst < 1.0, worst


def test_monotone_property():
    rng = np.random.default_rng(7)
    spec = make_spec(True, ("elu", "elu"), hidden=(16, 8))
    network = MiraNetwork(spec, seed=5)
    for key in network.params:
        network.params[key] = network.params[key] + rng.normal(0.0, 0.3, size=network.params[key].shape)
    scalars = rng.normal(size=(400, len(SIGNS)))
    categories = rng.integers(0, 6, size=400)
    base = network.predict_logits(scalars, categories)
    for index, sign in enumerate(SIGNS):
        if sign == 0:
            continue
        shifted = scalars.copy()
        shifted[:, index] += 0.7
        moved = network.predict_logits(shifted, categories)
        delta = (moved - base) * sign
        assert np.all(delta >= -1e-9), (index, delta.min())


def test_unconstrained_network_is_not_monotone():
    rng = np.random.default_rng(8)
    spec = make_spec(False, ("gelu", "gelu"), hidden=(16, 8))
    network = MiraNetwork(spec, seed=6)
    scalars = rng.normal(size=(400, len(SIGNS)))
    categories = rng.integers(0, 6, size=400)
    base = network.predict_logits(scalars, categories)
    shifted = scalars.copy()
    shifted[:, 5] += 0.7
    moved = network.predict_logits(shifted, categories)
    assert np.any(moved - base > 0) and np.any(moved - base < 0)


def test_dropout_changes_training_output_only():
    rng = np.random.default_rng(9)
    spec = make_spec(False, ("gelu", "gelu"), dropout=0.5)
    network = MiraNetwork(spec, seed=10)
    scalars, categories, _, _ = random_batch(rng, 64)
    eval_a = network.predict_logits(scalars, categories)
    eval_b = network.predict_logits(scalars, categories)
    assert np.array_equal(eval_a, eval_b)
    train_a, _ = network.forward(scalars, categories, train=True, rng=np.random.default_rng(1))
    train_b, _ = network.forward(scalars, categories, train=True, rng=np.random.default_rng(2))
    assert not np.allclose(train_a, train_b)


def test_state_roundtrip():
    spec = make_spec(True, ("elu", "elu"))
    first = MiraNetwork(spec, seed=1)
    second = MiraNetwork(spec, seed=2)
    second.load_state_dict(first.state_dict())
    rng = np.random.default_rng(3)
    scalars, categories, _, _ = random_batch(rng)
    assert np.allclose(first.predict_logits(scalars, categories), second.predict_logits(scalars, categories))


def test_adamw_reduces_loss():
    rng = np.random.default_rng(11)
    spec = make_spec(True, ("elu", "elu"), dropout=0.1)
    network = MiraNetwork(spec, seed=12)
    scalars = rng.normal(size=(256, len(SIGNS)))
    categories = rng.integers(0, 6, size=256)
    targets = (scalars[:, 0] - scalars[:, 5] + 0.3 * rng.normal(size=256) > 0).astype(np.float64)
    optimizer = AdamW(network.params, learning_rate=5e-3, weight_decay=1e-4)
    first_loss = loss_value(network, scalars, categories, targets, np.ones(256))
    for _ in range(300):
        logits, cache = network.forward(scalars, categories, train=True, rng=rng)
        _, dlogits = weighted_bce_with_logits(logits, targets)
        optimizer.step(network.params, network.backward(cache, dlogits))
    last_loss = loss_value(network, scalars, categories, targets, np.ones(256))
    assert last_loss < first_loss * 0.8, (first_loss, last_loss)
