"""Minimal local loader for caller-supplied JSONL datasets and cached residuals."""

import os
from dataclasses import dataclass

import torch

from lazarus.utils import load_jsonl


@dataclass
class DataItem:
    materialization_id: str
    split: str
    type: str
    data: dict
    representation: torch.Tensor | None = None

    @property
    def messages(self):
        return self.data.get("messages")

    @property
    def pool(self):
        return self.data.get("pool")

    @property
    def source_benchmark(self):
        return self.data.get("source_benchmark")

    @property
    def source_type(self):
        return self.data.get("source_type")

    @property
    def agent(self):
        return self.data.get("agent")


class LocalDataset:
    """In-memory collection of caller-supplied ``DataItem`` rows."""

    def __init__(self, items):
        self.items = list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def filter(self, *, split=None, type=None):
        splits = (split,) if isinstance(split, str) else tuple(split) if split is not None else None
        types = (type,) if isinstance(type, str) else tuple(type) if type is not None else None
        return LocalDataset([
            item for item in self.items
            if (splits is None or item.split in splits)
            and (types is None or item.type in types)
        ])


def load_local_dataset(
    dataset_dir,
    *,
    split=None,
    item_type=None,
    materialization_ids=None,
    load_representations=True,
    representation_mmap=False,
):
    """Load caller-supplied ``dataset.jsonl`` and optional ``representation.pt``.

    Expected layout under ``dataset_dir``:
      - ``dataset.jsonl``: one JSON object per line with ``materialization_id``,
        ``split``, ``type`` (``"pos"`` or ``"neg"``), and optional ``messages``
        and metadata fields.
      - ``representation/representation.pt`` or ``representation.pt`` (when
        ``load_representations=True``): mapping ``materialization_id -> Tensor``
        of shape ``(n_positions, hidden_dim)`` captured before the final MLP
        input norm.
    """
    dataset_dir = os.path.abspath(os.path.expanduser(dataset_dir))
    jsonl_path = os.path.join(dataset_dir, "dataset.jsonl")
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Expected local dataset file at {jsonl_path}")

    splits = (split,) if isinstance(split, str) else set(split) if split is not None else None
    types = (item_type,) if isinstance(item_type, str) else set(item_type) if item_type is not None else None
    allowed_ids = set(materialization_ids) if materialization_ids is not None else None

    representations = {}
    if load_representations:
        candidates = (
            os.path.join(dataset_dir, "representation", "representation.pt"),
            os.path.join(dataset_dir, "representation.pt"),
        )
        rep_path = next((path for path in candidates if os.path.isfile(path)), None)
        if rep_path is None:
            raise FileNotFoundError(
                f"Expected local representations at {candidates[0]} or {candidates[1]}"
            )
        loaded = torch.load(
            rep_path, map_location="cpu", weights_only=True, mmap=representation_mmap
        )
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict mapping materialization_id -> Tensor in {rep_path}")
        representations = loaded

    items = []
    for row in load_jsonl(jsonl_path):
        mat_id = row["materialization_id"]
        row_split = row["split"]
        row_type = row["type"]
        if splits is not None and row_split not in splits:
            continue
        if types is not None and row_type not in types:
            continue
        if allowed_ids is not None and mat_id not in allowed_ids:
            continue
        items.append(DataItem(
            materialization_id=mat_id,
            split=row_split,
            type=row_type,
            data=row,
            representation=representations.get(mat_id) if load_representations else None,
        ))
    return LocalDataset(items)
