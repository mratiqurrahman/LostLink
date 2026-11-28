from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import erf, expit

SQRT_2 = float(np.sqrt(2.0))
INV_SQRT_2PI = float(1.0 / np.sqrt(2.0 * np.pi))


def softplus(x):
    return np.logaddexp(0.0, x)


def act_gelu(z):
    cdf = 0.5 * (1.0 + erf(z / SQRT_2))
    out = z * cdf
    grad = cdf + z * np.exp(-0.5 * z * z) * INV_SQRT_2PI
    return out, grad


def act_elu(z):
    positive = z > 0
    shifted = np.expm1(np.minimum(z, 0.0))
    out = np.where(positive, z, shifted)
    grad = np.where(positive, 1.0, shifted + 1.0)
    return out, grad


def act_softplus(z):
    return softplus(z), expit(z)


def act_tanh(z):
    out = np.tanh(z)
    return out, 1.0 - out * out


def act_relu(z):
    positive = z > 0
    return np.where(positive, z, 0.0), positive.astype(z.dtype)


def act_none(z):
    return z, np.ones_like(z)


ACTIVATIONS = {
    "gelu": act_gelu,
    "elu": act_elu,
    "softplus": act_softplus,
    "tanh": act_tanh,
    "relu": act_relu,
    "none": act_none,
}

MONOTONE_ACTIVATIONS = ("elu", "softplus", "tanh", "relu")


@dataclass
class NetworkSpec:
    n_scalar: int
    n_categories: int
    embedding_dim: int
    hidden: tuple
    activations: tuple
    dropout: float
    dropout_after: int
    monotone: bool
    signs: tuple

    def to_dict(self):
        data = asdict(self)
        data["hidden"] = list(self.hidden)
        data["activations"] = list(self.activations)
        data["signs"] = list(self.signs)
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["hidden"] = tuple(data["hidden"])
        data["activations"] = tuple(data["activations"])
        data["signs"] = tuple(data["signs"])
        return cls(**data)


class MiraNetwork:
    def __init__(self, spec, seed=0, output_bias=0.0):
        if len(spec.hidden) != len(spec.activations):
            raise ValueError("hidden and activations must have the same length")
        if len(spec.signs) != spec.n_scalar:
            raise ValueError("signs must have one entry per scalar input")
        for name in spec.activations:
            if name not in ACTIVATIONS:
                raise ValueError("unknown activation: " + name)
            if spec.monotone and name not in MONOTONE_ACTIVATIONS:
                raise ValueError("activation is not monotone: " + name)
        self.spec = spec
        self.input_size = spec.n_scalar + spec.embedding_dim
        self.layer_sizes = [self.input_size] + list(spec.hidden) + [1]
        self.n_layers = len(self.layer_sizes) - 1
        self.constrained_rows = np.zeros(self.input_size, dtype=bool)
        self.row_signs = np.zeros(self.input_size, dtype=np.float64)
        if spec.monotone:
            for index, sign in enumerate(spec.signs):
                if sign != 0:
                    self.constrained_rows[index] = True
                    self.row_signs[index] = float(sign)
        self.params = self._init_params(np.random.default_rng(seed), output_bias)

    def _init_params(self, rng, output_bias):
        spec = self.spec
        params = {"emb": rng.normal(0.0, 0.1, size=(spec.n_categories, spec.embedding_dim))}
        for k in range(self.n_layers):
            fan_in = self.layer_sizes[k]
            fan_out = self.layer_sizes[k + 1]
            if not spec.monotone:
                std = np.sqrt(2.0 / fan_in) if k < self.n_layers - 1 else np.sqrt(1.0 / fan_in)
                weight = rng.normal(0.0, std, size=(fan_in, fan_out))
            else:
                weight = rng.uniform(0.0, 2.0 / fan_in, size=(fan_in, fan_out)) + 1e-3
                if k == 0:
                    free = rng.normal(0.0, np.sqrt(1.0 / fan_in), size=(fan_in, fan_out))
                    weight = np.where(self.constrained_rows[:, None], weight, free)
            params["W%d" % k] = weight
            params["b%d" % k] = np.zeros(fan_out)
        params["b%d" % (self.n_layers - 1)] = np.full(1, float(output_bias))
        return params

    def effective_weights(self):
        weights = []
        for k in range(self.n_layers):
            raw = self.params["W%d" % k]
            if not self.spec.monotone:
                weights.append(raw)
            elif k == 0:
                signed = np.abs(raw) * self.row_signs[:, None]
                weights.append(np.where(self.constrained_rows[:, None], signed, raw))
            else:
                weights.append(np.abs(raw))
        return weights

    def forward(self, scalars, categories, train=False, rng=None):
        spec = self.spec
        weights = self.effective_weights()
        activation = np.concatenate([scalars, self.params["emb"][categories]], axis=1)
        layers = []
        for k in range(self.n_layers - 1):
            pre = activation @ weights[k] + self.params["b%d" % k]
            out, grad = ACTIVATIONS[spec.activations[k]](pre)
            mask = None
            if train and spec.dropout > 0.0 and k == spec.dropout_after:
                keep = 1.0 - spec.dropout
                mask = (rng.random(out.shape) < keep).astype(np.float64) / keep
                out = out * mask
            layers.append((activation, grad, mask))
            activation = out
        last = self.n_layers - 1
        logits = (activation @ weights[last] + self.params["b%d" % last])[:, 0]
        cache = {
            "weights": weights,
            "layers": layers,
            "last_input": activation,
            "categories": categories,
        }
        return logits, cache

    def backward(self, cache, dlogits):
        spec = self.spec
        weights = cache["weights"]
        weight_grads = [None] * self.n_layers
        bias_grads = [None] * self.n_layers
        last = self.n_layers - 1
        delta = dlogits[:, None]
        weight_grads[last] = cache["last_input"].T @ delta
        bias_grads[last] = delta.sum(axis=0)
        delta = delta @ weights[last].T
        for k in range(self.n_layers - 2, -1, -1):
            layer_input, grad, mask = cache["layers"][k]
            if mask is not None:
                delta = delta * mask
            delta = delta * grad
            weight_grads[k] = layer_input.T @ delta
            bias_grads[k] = delta.sum(axis=0)
            delta = delta @ weights[k].T
        grads = {}
        for k in range(self.n_layers):
            grads["W%d" % k] = self._raw_weight_grad(k, weight_grads[k])
            grads["b%d" % k] = bias_grads[k]
        emb_grad = np.zeros_like(self.params["emb"])
        np.add.at(emb_grad, cache["categories"], delta[:, spec.n_scalar:])
        grads["emb"] = emb_grad
        return grads

    def _raw_weight_grad(self, k, weight_grad):
        if not self.spec.monotone:
            return weight_grad
        raw = self.params["W%d" % k]
        direction = np.where(raw >= 0.0, 1.0, -1.0)
        if k == 0:
            scale = direction * self.row_signs[:, None]
            return np.where(self.constrained_rows[:, None], weight_grad * scale, weight_grad)
        return weight_grad * direction

    def predict_logits(self, scalars, categories):
        logits, _ = self.forward(scalars, categories, train=False)
        return logits

    def state_dict(self):
        return {key: value.copy() for key, value in self.params.items()}

    def load_state_dict(self, state):
        for key in self.params:
            if key not in state:
                raise KeyError("missing parameter: " + key)
            if state[key].shape != self.params[key].shape:
                raise ValueError("shape mismatch for parameter: " + key)
            self.params[key] = np.array(state[key], dtype=np.float64, copy=True)

    def parameter_count(self):
        return int(sum(value.size for value in self.params.values()))


class AdamW:
    def __init__(self, params, learning_rate=1e-3, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0
        self.first = {key: np.zeros_like(value) for key, value in params.items()}
        self.second = {key: np.zeros_like(value) for key, value in params.items()}

    def step(self, params, grads):
        self.step_count += 1
        correction1 = 1.0 - self.beta1 ** self.step_count
        correction2 = 1.0 - self.beta2 ** self.step_count
        for key, grad in grads.items():
            first = self.first[key]
            second = self.second[key]
            first *= self.beta1
            first += (1.0 - self.beta1) * grad
            second *= self.beta2
            second += (1.0 - self.beta2) * grad * grad
            param = params[key]
            if key.startswith("W") and self.weight_decay > 0.0:
                param -= self.learning_rate * self.weight_decay * param
            param -= self.learning_rate * (first / correction1) / (np.sqrt(second / correction2) + self.eps)


def weighted_bce_with_logits(logits, targets, weights=None):
    count = float(len(targets))
    if weights is None:
        weights = np.ones_like(targets, dtype=np.float64)
    terms = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    loss = float(np.sum(weights * terms) / count)
    dlogits = weights * (expit(logits) - targets) / count
    return loss, dlogits
