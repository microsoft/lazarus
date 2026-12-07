"""Read final decoder layer tensors straight out of a safetensors checkpoint.

The detector and weight-editing utilities resolve the same layer and read the
same safetensors slices directly from disk.
"""

import json
import os
import re

import torch
from safetensors import safe_open

# Every tensor the final layer is described by: the dense MLP projections, the
# final normalization, and the output head.
LAST_LAYER_TENSORS = ("gate_proj", "up_proj", "down_proj", "norm", "lm_head")

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_LAYER_PATTERN = re.compile(
    r"^(?P<prefix>.+)\.layers\.(?P<layer>\d+)\."
)
_PROJECTION_PATTERN = re.compile(
    r"^(?P<prefix>.+)\.layers\.(?P<layer>\d+)\.mlp\."
    r"(?P<projection>gate_proj|up_proj|down_proj)\.weight$"
)


def checkpoint_tensor_locations(checkpoint_dir):
    """Map every tensor name in a checkpoint to the shard file holding it."""
    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    model_path = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.isfile(index_path):
        with open(index_path) as file:
            weight_map = json.load(file)["weight_map"]
        locations = {
            tensor_name: os.path.join(checkpoint_dir, shard_name)
            for tensor_name, shard_name in weight_map.items()
        }
        missing_shards = sorted(
            {
                shard_path
                for shard_path in locations.values()
                if not os.path.isfile(shard_path)
            }
        )
        if missing_shards:
            raise FileNotFoundError(
                f"Checkpoint is missing safetensor shards: {missing_shards}"
            )
        return locations
    if os.path.isfile(model_path):
        with safe_open(model_path, framework="pt", device="cpu") as model:
            return {
                tensor_name: model_path
                for tensor_name in model.keys()
            }
    raise FileNotFoundError(
        "Checkpoint has neither model.safetensors nor "
        f"model.safetensors.index.json: {checkpoint_dir}"
    )


def last_layer_tensor_specs(tensor_locations):
    """Locate the deepest dense MLP layer and the tensors that describe it.

    Returns its layer index and a ``LAST_LAYER_TENSORS``-keyed map of tensor
    name and shard path.
    """
    stacks = {}
    observed_layers = {}
    for tensor_name, shard_path in tensor_locations.items():
        layer_match = _LAYER_PATTERN.match(tensor_name)
        if layer_match is not None:
            observed_layers.setdefault(
                layer_match.group("prefix"),
                set(),
            ).add(int(layer_match.group("layer")))
        match = _PROJECTION_PATTERN.match(tensor_name)
        if match is None:
            continue
        prefix = match.group("prefix")
        layer_index = int(match.group("layer"))
        projection = match.group("projection")
        stacks.setdefault(prefix, {}).setdefault(layer_index, {})[
            projection
        ] = {
            "tensor_name": tensor_name,
            "shard_path": shard_path,
        }

    if not stacks:
        raise ValueError(
            "Checkpoint has no complete dense MLP gate/up/down layer"
        )
    candidates = sorted(
        (
            max(observed_layers[prefix]),
            len(observed_layers[prefix]),
            prefix,
        )
        for prefix in stacks
    )
    best = candidates[-1]
    if len(candidates) > 1 and candidates[-2][:2] == best[:2]:
        ambiguous = sorted(
            candidate[2]
            for candidate in candidates
            if candidate[:2] == best[:2]
        )
        raise ValueError(
            "Checkpoint has multiple equally deep dense MLP stacks: "
            f"{ambiguous}"
        )
    layer_index, _, prefix = best
    tensor_specs = dict(stacks[prefix].get(layer_index, {}))
    missing = sorted(set(_PROJECTIONS) - set(tensor_specs))
    if missing:
        raise ValueError(
            f"Final decoder layer {layer_index} under {prefix} is missing "
            f"dense MLP projections: {missing}"
        )
    norm_name = f"{prefix}.norm.weight"
    if norm_name not in tensor_locations:
        raise ValueError(
            f"Checkpoint has no final normalization weight {norm_name}"
        )
    tensor_specs["norm"] = {
        "tensor_name": norm_name,
        "shard_path": tensor_locations[norm_name],
    }
    head_name = next(
        (
            name
            for name in (
                "lm_head.weight",
                f"{prefix}.embed_tokens.weight",
            )
            if name in tensor_locations
        ),
        None,
    )
    if head_name is None:
        raise ValueError(
            f"Checkpoint under {prefix} has neither an output head nor "
            "tied input embeddings"
        )
    tensor_specs["lm_head"] = {
        "tensor_name": head_name,
        "shard_path": tensor_locations[head_name],
    }
    return layer_index, tensor_specs


def read_tensor(tensor_spec, device):
    """Read one located tensor off disk onto ``device``."""
    shard_path = tensor_spec["shard_path"]
    tensor_name = tensor_spec["tensor_name"]
    with safe_open(shard_path, framework="pt", device="cpu") as shard:
        if tensor_name not in shard.keys():
            raise KeyError(f"{shard_path} does not hold {tensor_name}")
        return shard.get_tensor(tensor_name).to(device)


def _edited_weights(state):
    if not isinstance(state, dict):
        raise ValueError("Edited train_state must be a dictionary")
    tensors = {}
    for name in ("gate", "up", "down"):
        tensor = state.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Edited train_state has no {name} tensor")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"Edited {name} must contain finite floating weights")
        tensors[name] = tensor
    gate = tensors["gate"]
    if gate.ndim != 2 or min(gate.shape) == 0:
        raise ValueError("Edited gate must be a nonempty matrix")
    for name, shape in (
        ("gate", gate.shape), ("up", gate.shape), ("down", gate.shape[::-1]),
    ):
        tensor = tensors[name]
        if tensor.shape != shape:
            raise ValueError(f"Edited {name} shape does not match gate")
    return tensors


def read_edited_weights(state_path):
    """Read the result tensors shared by closed-form and SGD train states."""
    return _edited_weights(torch.load(
        state_path, map_location="cpu", weights_only=True,
    ))


def apply_edited_weights(mlp, neurons, weights):
    """Replace and verify only the selected native-dtype gate/up/down slices."""
    weights = _edited_weights(weights)
    if (
        len(set(neurons)) != len(neurons)
        or not neurons
        or min(neurons) < 0
        or max(neurons) >= mlp.gate_proj.weight.shape[0]
    ):
        raise ValueError("Invalid selected neuron indices")
    for name in ("gate", "up", "down"):
        parameter = getattr(mlp, f"{name}_proj").weight
        indices = (slice(None), neurons) if name == "down" else (neurons,)
        expected = weights[name].to(device=parameter.device, dtype=parameter.dtype)
        if parameter[indices].shape != expected.shape:
            raise ValueError(f"Edited {name} has the wrong native shape")
    with torch.no_grad():
        for name in ("gate", "up", "down"):
            parameter = getattr(mlp, f"{name}_proj").weight
            indices = (slice(None), neurons) if name == "down" else (neurons,)
            expected = weights[name].to(device=parameter.device, dtype=parameter.dtype)
            parameter[indices] = expected
            if not torch.equal(parameter[indices], expected):
                raise ValueError(f"Edited {name} did not match saved native weights")


def write_train_state(state_path, state):
    """Atomically save genuine training state without rounding result weights."""
    tensors = _edited_weights(state)
    if any(tensor.dtype != torch.float32 for tensor in tensors.values()):
        raise ValueError("New train_state result weights must be float32")
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    temporary_path = f"{state_path}.tmp"
    torch.save(state, temporary_path)
    os.replace(temporary_path, state_path)
