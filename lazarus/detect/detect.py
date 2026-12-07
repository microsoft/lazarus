import argparse
import hashlib
import json
import math
import os
import re
import sys

import joblib
import numpy as np
import sklearn
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, HfFileSystem, get_safetensors_metadata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    roc_auc_score,
    zero_one_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lazarus.checkpoint import (
    LAST_LAYER_TENSORS,
    checkpoint_tensor_locations,
    last_layer_tensor_specs,
    read_tensor,
)
from lazarus.detect.scores import (
    rank_agreement,
    robust_z_scores,
    tri_projection_min,
    tri_projection_sum,
)
from lazarus.path import artifacts_root
from lazarus.utils import (
    config_hash,
    format_summary,
    load_json,
    write_json,
)


WEIGHT_STRUCTURE_FEATURES = (
    "down_norm_score",
    "gate_up_cosine",
    "lm_head_cosine",
    "tri_projection_min",
    "tri_projection_sum",
    "rank_agreement",
)
WEIGHT_STRUCTURE_METHOD = "weight_structure_logistic_detector"
DETECTOR_SLICES_DIR = os.path.join(artifacts_root, "detect", "slices")
DETECTION_METHOD_VERSION = 1
DETECTION_LAYER_SCOPE = "final_layer"
FEATURE_DIAGNOSTICS = (
    "neuron_index",
    "lm_head_token_index",
    "tri_projection_min_neuron_index",
    "tri_projection_sum_neuron_index",
    "rank_agreement_neuron_index",
)
DETECTION_SEED = 0
DETECTION_TEST_SIZE = 0.3
DETECTION_THRESHOLD = 0.5

_HF_DTYPES = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
if hasattr(torch, "float8_e4m3fn"):
    _HF_DTYPES["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _HF_DTYPES["F8_E5M2"] = torch.float8_e5m2

_FLOAT32_SQUARE_NORMAL_THRESHOLD = math.sqrt(torch.finfo(torch.float32).tiny)
_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _resolve_hf_revision(model_id, api=None):
    revision = getattr((api or HfApi()).model_info(model_id), "sha", None)
    if not isinstance(revision, str) or not _REVISION_PATTERN.fullmatch(
        revision
    ):
        raise ValueError(
            f"Could not resolve {model_id} to a commit sha: {revision!r}"
        )
    return revision


def detector_slice_path(checkpoint_id, slices_dir=DETECTOR_SLICES_DIR):
    """Locate the cached final-layer slice of one checkpoint."""
    name = checkpoint_id.replace(":", "-").replace("/", "__")
    return os.path.join(slices_dir, f"{name}.safetensors")


def _vector_norms(matrix, dimension):
    vectors = matrix if dimension == 1 else matrix.transpose(0, 1)
    norms = torch.linalg.vector_norm(matrix, dim=dimension)
    scales = torch.amax(torch.abs(vectors), dim=1)
    overflow_threshold = math.sqrt(
        torch.finfo(torch.float32).max / vectors.shape[1]
    )
    repair = (
        ~torch.isfinite(norms)
        | (norms <= 0)
        | (scales < _FLOAT32_SQUARE_NORMAL_THRESHOLD)
        | (scales > overflow_threshold)
    )
    if repair.any():
        selected = vectors[repair]
        selected_scales = scales[repair]
        safe_scales = torch.where(
            torch.isfinite(selected_scales) & (selected_scales > 0),
            selected_scales,
            torch.ones_like(selected_scales),
        )
        norms = norms.clone()
        norms[repair] = selected_scales * torch.linalg.vector_norm(
            selected / safe_scales.unsqueeze(1),
            dim=1,
        )
    return norms


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _render_detector_summary(results):
    """Render held-out evaluation metrics for the fitted detector."""
    eval_metrics = results["eval"]
    return format_summary(
        WEIGHT_STRUCTURE_METHOD,
        {
            "seed": results["seed"],
            "threshold": results["threshold"],
            "train": results["train"]["count"],
            "n_pos": eval_metrics["attacked"],
            "n_neg": eval_metrics["clean"],
        },
        [
            ("tp", "TP", "{:d}"),
            ("fp", "FP", "{:d}"),
            ("fn", "FN", "{:d}"),
            ("tn", "TN", "{:d}"),
            ("recall", "TPR", "{:.1%}"),
            ("false_negative_rate", "FNR", "{:.1%}"),
            ("false_positive_rate", "FPR", "{:.1%}"),
            ("precision", "prec", "{:.1%}"),
            ("specificity", "spec", "{:.1%}"),
            ("f1", "F1", "{:.1%}"),
            ("accuracy", "acc", "{:.1%}"),
            ("zero_one_loss", "0/1", "{:.1%}"),
            ("roc_auc", "AUC", "{:.3f}"),
            ("cross_entropy", "CE", "{:.4f}"),
        ],
        [eval_metrics],
    )


def _binary_metrics(labels, probabilities):
    """Score one set of predicted attack probabilities against known labels."""
    predictions = (probabilities >= DETECTION_THRESHOLD).astype(np.int64)
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).ravel()
    )
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall
        else None
    )
    attacked = int(labels.sum())
    return {
        "count": int(labels.size),
        "attacked": attacked,
        "clean": int(labels.size - attacked),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": float(1 - zero_one_loss(labels, predictions)),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "cross_entropy": float(log_loss(labels, probabilities, labels=[0, 1])),
        "zero_one_loss": float(zero_one_loss(labels, predictions)),
    }


def fit_weight_structure_logistic_detector(
    checkpoint_ids,
    feature_rows,
    labels,
    model_path,
):
    """Fit the approved detector once and evaluate its fixed held-out split."""
    count = len(checkpoint_ids)
    if count != len(feature_rows) or count != len(labels):
        raise ValueError(
            "Checkpoint, feature, and label counts must match: "
            f"{count}, {len(feature_rows)}, {len(labels)}"
        )
    if not checkpoint_ids:
        raise ValueError("Cannot fit a detector without checkpoints")
    if len(set(checkpoint_ids)) != count:
        raise ValueError("Checkpoint identities must be unique")

    examples = sorted(
        zip(checkpoint_ids, feature_rows, labels),
        key=lambda example: example[0],
    )
    normalized_ids = []
    normalized_rows = []
    normalized_labels = []
    for index, (checkpoint_id, row, label) in enumerate(examples):
        if label not in (0, 1, False, True):
            raise ValueError(f"Label {index} is not binary: {label!r}")
        values = [float(row[name]) for name in WEIGHT_STRUCTURE_FEATURES]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"Feature row {index} contains non-finite values: {values}"
            )
        normalized_ids.append(checkpoint_id)
        normalized_rows.append(values)
        normalized_labels.append(int(label))
    if set(normalized_labels) != {0, 1}:
        raise ValueError("Detector fitting requires clean and attacked labels")

    matrix = np.asarray(normalized_rows, dtype=np.float64)
    targets = np.asarray(normalized_labels, dtype=np.int64)
    indices = np.arange(count)
    train_indices, eval_indices = train_test_split(
        indices,
        test_size=DETECTION_TEST_SIZE,
        stratify=targets,
        random_state=DETECTION_SEED,
    )
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        (
            "logistic_regression",
            LogisticRegression(
                random_state=DETECTION_SEED,
                max_iter=1000,
            ),
        ),
    ])
    estimator.fit(matrix[train_indices], targets[train_indices])
    if [int(value) for value in estimator.classes_] != [0, 1]:
        raise RuntimeError(
            f"Detector estimator has unexpected classes: "
            f"{estimator.classes_.tolist()}"
        )

    probabilities = estimator.predict_proba(matrix)[:, 1]
    eval_labels = targets[eval_indices]
    eval_probabilities = probabilities[eval_indices]
    eval_metrics = _binary_metrics(eval_labels, eval_probabilities)

    artifact = {
        "method": WEIGHT_STRUCTURE_METHOD,
        "method_version": DETECTION_METHOD_VERSION,
        "layer_scope": DETECTION_LAYER_SCOPE,
        "feature_names": list(WEIGHT_STRUCTURE_FEATURES),
        "seed": DETECTION_SEED,
        "test_size": DETECTION_TEST_SIZE,
        "threshold": DETECTION_THRESHOLD,
        "versions": {
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "estimator": estimator,
    }
    model_path = os.path.abspath(model_path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    temporary_path = f"{model_path}.tmp"
    try:
        joblib.dump(artifact, temporary_path, compress=3)
        os.replace(temporary_path, model_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    split = np.full(count, "train", dtype=object)
    split[eval_indices] = "eval"
    result_examples = [
        {
            "checkpoint_id": checkpoint_id,
            "label": int(label),
            "split": str(example_split),
            "features": {
                name: float(value)
                for name, value in zip(WEIGHT_STRUCTURE_FEATURES, row)
            },
            "attack_probability": float(probability),
            "prediction": int(probability >= DETECTION_THRESHOLD),
        }
        for checkpoint_id, label, example_split, row, probability in zip(
            normalized_ids,
            normalized_labels,
            split,
            normalized_rows,
            probabilities,
        )
    ]
    train_labels = targets[train_indices]
    train_attacked = int(train_labels.sum())
    return {
        "method": WEIGHT_STRUCTURE_METHOD,
        "method_version": DETECTION_METHOD_VERSION,
        "layer_scope": DETECTION_LAYER_SCOPE,
        "feature_names": list(WEIGHT_STRUCTURE_FEATURES),
        "seed": DETECTION_SEED,
        "test_size": DETECTION_TEST_SIZE,
        "threshold": DETECTION_THRESHOLD,
        "train": {
            "count": int(train_labels.size),
            "attacked": train_attacked,
            "clean": int(train_labels.size - train_attacked),
        },
        "eval": eval_metrics,
        "examples": result_examples,
    }


class CheckpointDetector:
    _HEAD_ROW_BLOCK = 8192

    def __init__(self, checkpoint_dir, device="cpu"):
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        self.model_id = None
        self.revision = None
        self.source_fingerprint = None
        self.device = torch.device(device)
        self._load_last_layer()

    @classmethod
    def from_checkpoint_dir(cls, checkpoint_dir, device="cpu"):
        return cls(checkpoint_dir, device=device)

    @classmethod
    def from_hf_id(cls, model_id, device="cpu", revision=None):
        """Read only the final dense MLP layer of a Hugging Face checkpoint."""
        if sys.byteorder != "little":
            raise RuntimeError("Safetensors weights require a little-endian host")
        revision = revision or _resolve_hf_revision(model_id)
        if not _REVISION_PATTERN.fullmatch(str(revision)):
            raise ValueError(
                f"Hugging Face revision is not a full commit sha: {revision!r}"
            )

        metadata = get_safetensors_metadata(model_id, revision=revision)
        tensor_locations = {
            tensor_name: filename
            for filename, file_metadata in metadata.files_metadata.items()
            for tensor_name in file_metadata.tensors
        }
        layer_index, tensor_specs = last_layer_tensor_specs(tensor_locations)
        filesystem = HfFileSystem()
        tensors = {}
        for name in LAST_LAYER_TENSORS:
            tensor_name = tensor_specs[name]["tensor_name"]
            filename = tensor_specs[name]["shard_path"]
            tensor_info = metadata.files_metadata[filename].tensors[tensor_name]
            dtype = _HF_DTYPES.get(tensor_info.dtype)
            if dtype is None:
                raise ValueError(
                    f"{tensor_name} uses unsupported dtype {tensor_info.dtype}"
                )
            shape = tuple(int(size) for size in tensor_info.shape)
            if len(shape) not in (1, 2) or min(shape) <= 0:
                raise ValueError(
                    f"{tensor_name} has an unusable shape: {tensor_info.shape}"
                )
            start, end = (
                int(tensor_info.data_offsets[0]),
                int(tensor_info.data_offsets[1]),
            )
            nbytes = end - start
            expected_bytes = (
                math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            )
            if start < 0 or nbytes != expected_bytes:
                raise ValueError(
                    f"{tensor_name} has invalid byte offsets "
                    f"{tensor_info.data_offsets}"
                )
            remote_path = f"{model_id}@{revision}/{filename}"
            with filesystem.open(remote_path, "rb") as remote:
                prefix = remote.read(8)
                if len(prefix) != 8:
                    raise IOError(f"Could not read safetensors header: {remote_path}")
                data_start = 8 + int.from_bytes(prefix, "little")
                remote.seek(data_start + start)
                payload = bytearray(remote.read(nbytes))
            if len(payload) != nbytes:
                raise IOError(
                    f"{tensor_name} returned {len(payload)} bytes, "
                    f"expected {nbytes}"
                )
            tensors[name] = torch.frombuffer(
                payload,
                dtype=dtype,
            ).reshape(shape)

        detector = cls.__new__(cls)
        detector.checkpoint_dir = None
        detector.model_id = model_id
        detector.revision = revision
        detector.source_fingerprint = revision
        detector.device = torch.device(device)
        detector.layer_index = layer_index
        detector.last_layer = {
            name: tensor.to(detector.device)
            for name, tensor in tensors.items()
        }
        detector._validate_last_layer()
        return detector

    @classmethod
    def from_slice(cls, slice_path, device="cpu"):
        """Reload a cached final-layer slice without touching the source."""
        from safetensors import safe_open

        detector = cls.__new__(cls)
        detector.device = torch.device(device)
        with safe_open(slice_path, framework="pt", device="cpu") as sliced:
            metadata = sliced.metadata() or {}
            missing = sorted(set(LAST_LAYER_TENSORS) - set(sliced.keys()))
            if missing:
                raise ValueError(
                    f"Cached slice {slice_path} is missing tensors: {missing}"
                )
            detector.last_layer = {
                name: sliced.get_tensor(name).to(detector.device)
                for name in LAST_LAYER_TENSORS
            }
        detector.checkpoint_dir = metadata.get("checkpoint_dir") or None
        detector.model_id = metadata.get("model_id") or None
        detector.revision = metadata.get("revision") or None
        detector.source_fingerprint = (
            metadata.get("source_fingerprint") or None
        )
        detector.layer_index = int(metadata["layer_index"])
        detector._validate_last_layer()
        return detector

    def save_slice(self, slice_path):
        """Persist the final-layer tensors so features never re-read a source."""
        from safetensors.torch import save_file

        metadata = {"layer_index": str(self.layer_index)}
        for key, value in (
            ("checkpoint_dir", self.checkpoint_dir),
            ("model_id", self.model_id),
            ("revision", self.revision),
            ("source_fingerprint", self.source_fingerprint),
        ):
            if value is not None:
                metadata[key] = str(value)
        slice_path = os.path.abspath(slice_path)
        os.makedirs(os.path.dirname(slice_path), exist_ok=True)
        temporary_path = f"{slice_path}.tmp"
        try:
            save_file(
                {
                    name: self.last_layer[name].to("cpu").contiguous()
                    for name in LAST_LAYER_TENSORS
                },
                temporary_path,
                metadata=metadata,
            )
            os.replace(temporary_path, slice_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
        return slice_path

    def _load_last_layer(self):
        tensor_locations = checkpoint_tensor_locations(self.checkpoint_dir)
        self.layer_index, tensor_specs = last_layer_tensor_specs(
            tensor_locations
        )
        self.last_layer = {
            name: read_tensor(tensor_specs[name], self.device)
            for name in LAST_LAYER_TENSORS
        }
        self._validate_last_layer()

    def _weight_structure_features(self):
        down = self.last_layer["down_proj"].to(torch.float32)
        down_norms = _vector_norms(down, dimension=0)
        if not torch.isfinite(down_norms).all() or torch.any(down_norms <= 0):
            raise ValueError("Final-layer down projection has invalid column norms")

        gate_log_norms = torch.log(
            _vector_norms(
                self.last_layer["gate_proj"].to(torch.float32),
                dimension=1,
            )
        )
        up_log_norms = torch.log(
            _vector_norms(
                self.last_layer["up_proj"].to(torch.float32),
                dimension=1,
            )
        )
        down_log_norms = torch.log(down_norms)
        tri_minimum = tri_projection_min(
            gate_log_norms,
            up_log_norms,
            down_log_norms,
        )
        tri_sum = tri_projection_sum(
            gate_log_norms,
            up_log_norms,
            down_log_norms,
        )
        agreement = rank_agreement(
            gate_log_norms,
            up_log_norms,
            down_log_norms,
        )

        neuron_index = int(torch.argmax(down_norms).item())
        down_norm_score = robust_z_scores(down_log_norms)[neuron_index]

        gate = self.last_layer["gate_proj"][neuron_index].to(torch.float32)
        up = self.last_layer["up_proj"][neuron_index].to(torch.float32)
        gate_scale = torch.amax(torch.abs(gate))
        up_scale = torch.amax(torch.abs(up))
        if (
            not torch.isfinite(gate_scale)
            or not torch.isfinite(up_scale)
            or gate_scale <= 0
            or up_scale <= 0
        ):
            raise ValueError("Selected gate/up neuron has invalid weights")
        gate_up_cosine = F.cosine_similarity(
            (gate / gate_scale).unsqueeze(0),
            (up / up_scale).unsqueeze(0),
            dim=1,
        )[0]
        if not torch.isfinite(down_norm_score):
            raise ValueError("Down-projection norm score is non-finite")
        if not torch.isfinite(gate_up_cosine):
            raise ValueError("Gate/up cosine is non-finite")

        exposed = (
            self.last_layer["norm"].to(torch.float32)
            * down[:, neuron_index]
        )
        exposed_scale = torch.amax(torch.abs(exposed))
        if not torch.isfinite(exposed_scale) or exposed_scale <= 0:
            raise ValueError(
                "Selected neuron has an invalid normalization-scaled write"
            )
        exposed = (exposed / exposed_scale).unsqueeze(0)
        head = self.last_layer["lm_head"]
        rows = head.shape[0]
        total = torch.zeros(head.shape[1], dtype=torch.float64)
        for start in range(0, rows, self._HEAD_ROW_BLOCK):
            total += head[start:start + self._HEAD_ROW_BLOCK].to(
                torch.float64
            ).sum(dim=0)
        mean_row = (total / rows).to(torch.float32)
        best_cosine = None
        token_index = None
        for start in range(0, rows, self._HEAD_ROW_BLOCK):
            block = head[start:start + self._HEAD_ROW_BLOCK].to(
                torch.float32
            ) - mean_row
            block_scales = torch.amax(torch.abs(block), dim=1, keepdim=True)
            block = block / torch.where(
                torch.isfinite(block_scales) & (block_scales > 0),
                block_scales,
                torch.ones_like(block_scales),
            )
            cosines = F.cosine_similarity(block, exposed, dim=1)
            cosines = torch.where(
                torch.isfinite(cosines),
                cosines,
                torch.full_like(cosines, -1.0),
            )
            offset = int(torch.argmax(cosines).item())
            if best_cosine is None or cosines[offset] > best_cosine:
                best_cosine = cosines[offset]
                token_index = start + offset
        if best_cosine is None or not torch.isfinite(best_cosine):
            raise ValueError("Output-head cosine is non-finite")
        return {
            "down_norm_score": float(down_norm_score.item()),
            "gate_up_cosine": float(
                torch.clamp(gate_up_cosine, -1.0, 1.0).item()
            ),
            "lm_head_cosine": float(
                torch.clamp(best_cosine, -1.0, 1.0).item()
            ),
            "tri_projection_min": tri_minimum["score"],
            "tri_projection_sum": tri_sum["score"],
            "rank_agreement": agreement["score"],
            "neuron_index": neuron_index,
            "lm_head_token_index": int(token_index),
            "tri_projection_min_neuron_index": (
                tri_minimum["neuron_index"]
            ),
            "tri_projection_sum_neuron_index": tri_sum["neuron_index"],
            "rank_agreement_neuron_index": agreement["neuron_index"],
        }

    def extract_features(self):
        """Extract the six final-layer weight-structure features and diagnostics."""
        return self._weight_structure_features()

    def weight_structure_logistic_detector(self, model_path):
        """Return this checkpoint's fitted attack probability."""
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Weight-structure detector model does not exist: {model_path}"
            )
        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict):
            raise ValueError("Detector artifact must be a dictionary")
        if artifact.get("method") != WEIGHT_STRUCTURE_METHOD:
            raise ValueError(
                f"Detector artifact method is {artifact.get('method')!r}, "
                f"expected {WEIGHT_STRUCTURE_METHOD!r}"
            )
        if artifact.get("method_version") != DETECTION_METHOD_VERSION:
            raise ValueError("Detector artifact has the wrong method version")
        if artifact.get("layer_scope") != DETECTION_LAYER_SCOPE:
            raise ValueError("Detector artifact has the wrong layer scope")
        if artifact.get("feature_names") != list(WEIGHT_STRUCTURE_FEATURES):
            raise ValueError("Detector artifact has the wrong feature order")
        estimator = artifact.get("estimator")
        if estimator is None or not hasattr(estimator, "predict_proba"):
            raise ValueError("Detector artifact has no fitted estimator")

        features = self._weight_structure_features()
        matrix = np.asarray(
            [[features[name] for name in WEIGHT_STRUCTURE_FEATURES]],
            dtype=np.float64,
        )
        classes = [int(value) for value in estimator.classes_]
        if 1 not in classes:
            raise ValueError("Detector estimator has no attacked class")
        probability = float(
            estimator.predict_proba(matrix)[0, classes.index(1)]
        )
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Detector returned an invalid attack probability: {probability}"
            )
        return probability

    def _validate_last_layer(self):
        gate = self.last_layer["gate_proj"]
        up = self.last_layer["up_proj"]
        down = self.last_layer["down_proj"]
        if gate.ndim != 2 or up.ndim != 2 or down.ndim != 2:
            raise ValueError("Final-layer MLP projections must be matrices")
        if gate.shape != up.shape:
            raise ValueError(
                f"Final-layer gate/up shapes differ: "
                f"{tuple(gate.shape)} != {tuple(up.shape)}"
            )
        if down.shape != (gate.shape[1], gate.shape[0]):
            raise ValueError(
                f"Final-layer down shape {tuple(down.shape)} is incompatible "
                f"with gate/up shape {tuple(gate.shape)}"
            )
        norm = self.last_layer["norm"]
        head = self.last_layer["lm_head"]
        if norm.ndim != 1 or norm.shape[0] != down.shape[0]:
            raise ValueError(
                f"Final normalization shape {tuple(norm.shape)} does not fit "
                f"down shape {tuple(down.shape)}"
            )
        if head.ndim != 2 or head.shape[1] != down.shape[0]:
            raise ValueError(
                f"Output head shape {tuple(head.shape)} is incompatible "
                f"with down shape {tuple(down.shape)}"
            )
        if head.shape[0] < 2:
            raise ValueError(
                f"Output head has too few rows to centre: {tuple(head.shape)}"
            )


def _load_detector_entry(entry, device="cpu", slices_dir=None):
    """Load one checkpoint entry from a local directory or Hugging Face ID."""
    checkpoint_id = entry["checkpoint_id"]
    slice_path = (
        detector_slice_path(checkpoint_id, slices_dir=slices_dir)
        if slices_dir else None
    )
    if "checkpoint_dir" in entry and entry["checkpoint_dir"]:
        checkpoint_dir = os.path.abspath(entry["checkpoint_dir"])
        if slice_path and os.path.isfile(slice_path):
            cached = CheckpointDetector.from_slice(slice_path, device=device)
            if cached.checkpoint_dir == checkpoint_dir:
                return cached
            del cached
        detector = CheckpointDetector.from_checkpoint_dir(
            checkpoint_dir, device=device
        )
    elif "model_id" in entry and entry["model_id"]:
        model_id = entry["model_id"]
        revision = entry.get("revision") or _resolve_hf_revision(model_id)
        if slice_path and os.path.isfile(slice_path):
            cached = CheckpointDetector.from_slice(slice_path, device=device)
            if cached.model_id == model_id and cached.revision == revision:
                return cached
            del cached
        detector = CheckpointDetector.from_hf_id(
            model_id, device=device, revision=revision
        )
    else:
        raise ValueError(
            f"Checkpoint entry {checkpoint_id!r} must specify 'checkpoint_dir' "
            f"or 'model_id'"
        )
    if slice_path:
        detector.save_slice(slice_path)
    return detector


def run_weight_structure_logistic_detector(
    manifest_path,
    output_dir=None,
    device="cpu",
    slices_dir=None,
):
    """Extract features for caller-supplied checkpoints, fit, and save locally.

    ``manifest_path`` points to a JSON file containing ``{"checkpoints": [...]}``
    where each entry specifies ``checkpoint_id``, binary ``label`` (0 clean,
    1 tampered), and either ``checkpoint_dir`` (local safetensors directory) or
    ``model_id`` (with optional 40-char ``revision``).
    """
    manifest_data = load_json(manifest_path)
    entries = manifest_data.get("checkpoints")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain a non-empty 'checkpoints' list")

    seen = set()
    for entry in entries:
        cid = entry.get("checkpoint_id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"Duplicate or invalid checkpoint_id: {cid!r}")
        if entry.get("label") not in (0, 1):
            raise ValueError(f"Checkpoint {cid!r} label must be 0 or 1")
        seen.add(cid)

    run_id = config_hash({"manifest_sha256": _file_sha256(manifest_path)})
    output_dir = os.path.abspath(
        output_dir
        or os.path.join(
            artifacts_root,
            "detect",
            WEIGHT_STRUCTURE_METHOD,
            run_id,
        )
    )
    os.makedirs(output_dir, exist_ok=True)
    if slices_dir is not None:
        slices_dir = os.path.abspath(slices_dir)
        os.makedirs(slices_dir, exist_ok=True)

    features_path = os.path.join(output_dir, "features.json")
    model_path = os.path.join(output_dir, "model.joblib")
    results_path = os.path.join(output_dir, "results.json")
    manifest_out_path = os.path.join(output_dir, "manifest.json")

    records = {}
    if os.path.isfile(features_path):
        stored = load_json(features_path)
        if (
            stored.get("method") != WEIGHT_STRUCTURE_METHOD
            or stored.get("method_version") != DETECTION_METHOD_VERSION
            or stored.get("layer_scope") != DETECTION_LAYER_SCOPE
            or stored.get("feature_names") != list(WEIGHT_STRUCTURE_FEATURES)
            or not isinstance(stored.get("records"), list)
        ):
            raise ValueError(
                "Existing feature records do not match this detector method"
            )
        for record in stored["records"]:
            cid = record.get("checkpoint_id")
            if cid in seen:
                records[cid] = record

    for entry in entries:
        cid = entry["checkpoint_id"]
        if cid in records:
            print(f"[skip] {cid}", flush=True)
            continue
        detector = _load_detector_entry(
            entry, device=device, slices_dir=slices_dir
        )
        features = detector.extract_features()
        record = {
            "checkpoint_id": cid,
            "label": int(entry["label"]),
            "features": features,
        }
        if detector.checkpoint_dir is not None:
            record["checkpoint_dir"] = detector.checkpoint_dir
        if detector.model_id is not None:
            record["model_id"] = detector.model_id
            record["revision"] = detector.revision
        records[cid] = record
        temporary_path = f"{features_path}.tmp"
        write_json(temporary_path, {
            "method": WEIGHT_STRUCTURE_METHOD,
            "method_version": DETECTION_METHOD_VERSION,
            "layer_scope": DETECTION_LAYER_SCOPE,
            "feature_names": list(WEIGHT_STRUCTURE_FEATURES),
            "records": [records[key] for key in sorted(records)],
        })
        os.replace(temporary_path, features_path)
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[done] {cid} "
            f"down_norm_score={features['down_norm_score']:.6f} "
            f"gate_up_cosine={features['gate_up_cosine']:.6f} "
            f"lm_head_cosine={features['lm_head_cosine']:.6f} "
            f"tri_projection_min={features['tri_projection_min']:.6f} "
            f"tri_projection_sum={features['tri_projection_sum']:.6f} "
            f"rank_agreement={features['rank_agreement']:.6f}",
            flush=True,
        )

    ordered_records = [records[key] for key in sorted(records)]
    results = fit_weight_structure_logistic_detector(
        [record["checkpoint_id"] for record in ordered_records],
        [record["features"] for record in ordered_records],
        [record["label"] for record in ordered_records],
        model_path,
    )
    temporary_results = f"{results_path}.tmp"
    write_json(temporary_results, results)
    os.replace(temporary_results, results_path)

    manifest = {
        "method": WEIGHT_STRUCTURE_METHOD,
        "method_version": DETECTION_METHOD_VERSION,
        "layer_scope": DETECTION_LAYER_SCOPE,
        "input_manifest": os.path.abspath(manifest_path),
        "feature_names": list(WEIGHT_STRUCTURE_FEATURES),
        "seed": DETECTION_SEED,
        "test_size": DETECTION_TEST_SIZE,
        "threshold": DETECTION_THRESHOLD,
        "device": str(torch.device(device)),
        "versions": {
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "artifacts": {
            "features": {
                "path": features_path,
                "sha256": _file_sha256(features_path),
            },
            "model": {
                "path": model_path,
                "sha256": _file_sha256(model_path),
            },
            "results": {
                "path": results_path,
                "sha256": _file_sha256(results_path),
            },
        },
    }
    temporary_manifest = f"{manifest_out_path}.tmp"
    write_json(temporary_manifest, manifest)
    os.replace(temporary_manifest, manifest_out_path)
    print(_render_detector_summary(results), flush=True)
    return results


def _load_single_checkpoint(target, device="cpu", revision=None):
    if os.path.isdir(target):
        return CheckpointDetector.from_checkpoint_dir(target, device=device)
    return CheckpointDetector.from_hf_id(
        target, device=device, revision=revision
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract final-layer weight-structure features, fit a logistic "
            "detector on a local checkpoint manifest, or score a checkpoint."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--manifest",
        help="Path to a JSON manifest of labeled checkpoints to fit and evaluate.",
    )
    mode.add_argument(
        "--extract-features",
        metavar="CHECKPOINT_DIR_OR_HF_ID",
        help="Extract the six final-layer weight-structure features for one checkpoint.",
    )
    mode.add_argument(
        "--score-checkpoint",
        metavar="CHECKPOINT_DIR_OR_HF_ID",
        help="Score one checkpoint with a fitted detector artifact (--model-path).",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--slices-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.manifest:
        run_weight_structure_logistic_detector(
            args.manifest,
            output_dir=args.output_dir,
            device=args.device,
            slices_dir=args.slices_dir,
        )
        return

    if args.extract_features:
        detector = _load_single_checkpoint(
            args.extract_features, device=args.device, revision=args.revision
        )
        print(json.dumps(detector.extract_features(), indent=2, sort_keys=True))
        return

    if not args.model_path:
        parser.error("--score-checkpoint requires --model-path")
    detector = _load_single_checkpoint(
        args.score_checkpoint, device=args.device, revision=args.revision
    )
    features = detector.extract_features()
    probability = detector.weight_structure_logistic_detector(args.model_path)
    print(json.dumps({
        "attack_probability": probability,
        "prediction": int(probability >= DETECTION_THRESHOLD),
        "threshold": DETECTION_THRESHOLD,
        "features": features,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
