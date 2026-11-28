import json
import os

import numpy as np

from .engine import MiraNetwork, NetworkSpec
from .metrics import sigmoid

ARCHITECTURES = ("monotone", "gelu_mlp", "doc_exact")


def build_spec(config, builder):
    architecture = config.architecture
    hidden = tuple(config.hidden)
    override = None if config.activation == "default" else config.activation
    if architecture == "monotone":
        activations = ((override or "tanh"),) * len(hidden)
        monotone = True
    elif architecture == "gelu_mlp":
        activations = ((override or "gelu"),) * len(hidden)
        monotone = False
    elif architecture == "doc_exact":
        if len(hidden) != 2:
            raise ValueError("doc_exact requires exactly two hidden sizes")
        activations = ("gelu", "none")
        monotone = False
    else:
        raise ValueError("architecture must be one of: " + ", ".join(ARCHITECTURES))
    return NetworkSpec(
        n_scalar=builder.n_scalar,
        n_categories=builder.n_categories,
        embedding_dim=int(config.embedding_dim),
        hidden=hidden,
        activations=activations,
        dropout=float(config.dropout),
        dropout_after=0,
        monotone=monotone,
        signs=tuple(builder.signs),
    )


class EnsembleModel:
    def __init__(self, spec, networks):
        self.spec = spec
        self.networks = list(networks)

    def member_logits(self, scalars, categories):
        return np.stack([network.predict_logits(scalars, categories) for network in self.networks], axis=0)

    def predict_logits(self, scalars, categories):
        return self.member_logits(scalars, categories).mean(axis=0)

    def predict_proba(self, scalars, categories):
        return sigmoid(self.predict_logits(scalars, categories))

    def parameter_count(self):
        return int(sum(network.parameter_count() for network in self.networks))

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        arrays = {}
        for index, network in enumerate(self.networks):
            for key, value in network.state_dict().items():
                arrays["member%d__%s" % (index, key)] = value
        np.savez(os.path.join(directory, "ensemble_weights.npz"), **arrays)
        with open(os.path.join(directory, "network_spec.json"), "w", encoding="utf-8") as handle:
            json.dump({"members": len(self.networks), "spec": self.spec.to_dict()}, handle, indent=2)

    @classmethod
    def load(cls, directory):
        with open(os.path.join(directory, "network_spec.json"), "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        spec = NetworkSpec.from_dict(meta["spec"])
        weights = np.load(os.path.join(directory, "ensemble_weights.npz"))
        networks = []
        for index in range(int(meta["members"])):
            network = MiraNetwork(spec, seed=0)
            prefix = "member%d__" % index
            state = {key[len(prefix):]: weights[key] for key in weights.files if key.startswith(prefix)}
            network.load_state_dict(state)
            networks.append(network)
        return cls(spec, networks)
