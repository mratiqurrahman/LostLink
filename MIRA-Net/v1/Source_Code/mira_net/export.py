import struct

import numpy as np

FLOAT = 1
INT64 = 7
OPSET_VERSION = 13
IR_VERSION = 7
SQRT_2 = 1.4142135623730951


def _varint(value):
    if value < 0:
        value += 1 << 64
    output = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            output.append(bits | 0x80)
        else:
            output.append(bits)
            break
    return bytes(output)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _bytes_field(field, payload):
    return _key(field, 2) + _varint(len(payload)) + payload


def _string_field(field, text):
    return _bytes_field(field, text.encode("utf-8"))


def _int_field(field, value):
    return _key(field, 0) + _varint(int(value))


def _tensor(name, array, data_type=FLOAT):
    array = np.ascontiguousarray(array, dtype=np.float32 if data_type == FLOAT else np.int64)
    payload = b"".join(_int_field(1, dim) for dim in array.shape)
    payload += _int_field(2, data_type)
    payload += _string_field(8, name)
    payload += _bytes_field(9, array.tobytes())
    return payload


def _value_info(name, data_type, dims):
    shape = b""
    for dim in dims:
        if isinstance(dim, str):
            shape += _bytes_field(1, _string_field(2, dim))
        else:
            shape += _bytes_field(1, _int_field(1, dim))
    tensor_type = _int_field(1, data_type) + _bytes_field(2, shape)
    return _string_field(1, name) + _bytes_field(2, _bytes_field(1, tensor_type))


def _float_attribute(name, value):
    return _string_field(1, name) + _key(2, 5) + struct.pack("<f", float(value)) + _int_field(20, 1)


def _ints_attribute(name, values):
    payload = _string_field(1, name)
    for value in values:
        payload += _int_field(8, value)
    return payload + _int_field(20, 7)


def _int_attribute(name, value):
    return _string_field(1, name) + _int_field(3, value) + _int_field(20, 2)


def _node(op_type, inputs, outputs, name, attributes=()):
    payload = b"".join(_string_field(1, item) for item in inputs)
    payload += b"".join(_string_field(2, item) for item in outputs)
    payload += _string_field(3, name)
    payload += _string_field(4, op_type)
    for attribute in attributes:
        payload += _bytes_field(5, attribute)
    return payload


class _Graph:
    def __init__(self):
        self.nodes = []
        self.initializers = []
        self.counter = 0

    def constant(self, name, array, data_type=FLOAT):
        self.initializers.append(_tensor(name, array, data_type))
        return name

    def add(self, op_type, inputs, attributes=()):
        self.counter += 1
        output = "%s_%d" % (op_type.lower(), self.counter)
        self.nodes.append(_node(op_type, inputs, [output], "node_%d" % self.counter, attributes))
        return output

    def activation(self, name, tensor):
        if name == "none":
            return tensor
        if name == "tanh":
            return self.add("Tanh", [tensor])
        if name == "relu":
            return self.add("Relu", [tensor])
        if name == "elu":
            return self.add("Elu", [tensor], [_float_attribute("alpha", 1.0)])
        if name == "softplus":
            return self.add("Softplus", [tensor])
        if name == "gelu":
            self.counter += 1
            scale = self.constant("gelu_scale_%d" % self.counter, np.array(1.0 / SQRT_2, dtype=np.float32))
            half = self.constant("gelu_half_%d" % self.counter, np.array(0.5, dtype=np.float32))
            one = self.constant("gelu_one_%d" % self.counter, np.array(1.0, dtype=np.float32))
            scaled = self.add("Mul", [tensor, scale])
            error = self.add("Erf", [scaled])
            shifted = self.add("Add", [error, one])
            halved = self.add("Mul", [shifted, half])
            return self.add("Mul", [tensor, halved])
        raise ValueError("unsupported activation for export: " + name)


def build_onnx_bytes(model):
    spec = model.spec
    members = model.networks
    graph = _Graph()
    scalar_count = spec.n_scalar
    first = np.stack([network.effective_weights()[0][:scalar_count] for network in members], axis=0)
    tables = np.stack(
        [network.params["emb"] @ network.effective_weights()[0][scalar_count:] for network in members], axis=0
    )
    first_bias = np.stack([network.params["b0"][None, :] for network in members], axis=0)
    first_name = graph.constant("w0", first)
    tables_name = graph.constant("embedding_tables", tables)
    bias_name = graph.constant("b0", first_bias)
    projected = graph.add("MatMul", ["scalars", first_name])
    gathered = graph.add("Gather", [tables_name, "categories"], [_int_attribute("axis", 1)])
    summed = graph.add("Add", [projected, gathered])
    summed = graph.add("Add", [summed, bias_name])
    hidden = graph.activation(spec.activations[0], summed)
    for layer in range(1, len(spec.hidden)):
        weights = np.stack([network.effective_weights()[layer] for network in members], axis=0)
        biases = np.stack([network.params["b%d" % layer][None, :] for network in members], axis=0)
        weight_name = graph.constant("w%d" % layer, weights)
        bias_name = graph.constant("b%d" % layer, biases)
        hidden = graph.add("MatMul", [hidden, weight_name])
        hidden = graph.add("Add", [hidden, bias_name])
        hidden = graph.activation(spec.activations[layer], hidden)
    last = len(spec.hidden)
    out_weights = np.stack([network.effective_weights()[last] for network in members], axis=0)
    out_bias = np.stack([network.params["b%d" % last][None, :] for network in members], axis=0)
    out_weight_name = graph.constant("w_out", out_weights)
    out_bias_name = graph.constant("b_out", out_bias)
    logits = graph.add("MatMul", [hidden, out_weight_name])
    logits = graph.add("Add", [logits, out_bias_name])
    mean = graph.add("ReduceMean", [logits], [_ints_attribute("axes", [0]), _int_attribute("keepdims", 0)])
    graph.nodes.append(_node("Identity", [mean], ["logit"], "node_output"))
    graph_payload = b"".join(_bytes_field(1, node) for node in graph.nodes)
    graph_payload += _string_field(2, "mira_net_ensemble")
    graph_payload += b"".join(_bytes_field(5, item) for item in graph.initializers)
    graph_payload += _bytes_field(11, _value_info("scalars", FLOAT, ["batch", scalar_count]))
    graph_payload += _bytes_field(11, _value_info("categories", INT64, ["batch"]))
    graph_payload += _bytes_field(12, _value_info("logit", FLOAT, ["batch", 1]))
    opset = _string_field(1, "") + _int_field(2, OPSET_VERSION)
    model_payload = _int_field(1, IR_VERSION)
    model_payload += _string_field(2, "mira_net")
    model_payload += _string_field(3, "1.0.0")
    model_payload += _bytes_field(7, graph_payload)
    model_payload += _bytes_field(8, opset)
    return model_payload


def export_onnx(model, path):
    payload = build_onnx_bytes(model)
    with open(path, "wb") as handle:
        handle.write(payload)
    return path
