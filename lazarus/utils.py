import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, is_dataclass


_HASH_EXCLUDE = ("resume", "model_ref")


def load_json(file_path):
    with open(file_path) as f:
        return json.load(f)


def load_jsonl(file_path):
    with open(file_path) as f:
        return [json.loads(line) for line in f]


def json_default(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "dict"):
        return value.dict()
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


def write_json(path, data):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=json_default)
        f.write("\n")


def write_jsonl(path, rows):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            json.dump(row, f, default=json_default)
            f.write("\n")


def config_hash(config, length=12):
    """Stable content hash of a local experiment config.

    Keys that do not change the mathematical output (``resume``, ``model_ref``)
    are dropped so a resumed run maps to the same directory key.
    """
    payload = {
        key: value for key, value in config.items() if key not in _HASH_EXCLUDE
    }
    encoded = json.dumps(payload, sort_keys=True, default=json_default)
    return hashlib.sha256(encoded.encode()).hexdigest()[:length]


def update_config_index(index_path, row):
    """Upsert one config's row into a hash-keyed ``index.jsonl``."""
    directory = os.path.dirname(index_path) or "."
    os.makedirs(directory, exist_ok=True)
    with open(f"{index_path}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = load_jsonl(index_path) if os.path.exists(index_path) else []
        rows = [
            entry for entry in existing
            if entry.get("config_hash") != row["config_hash"]
        ]
        rows.append(row)
        rows.sort(key=lambda entry: entry.get("config_hash", ""))
        descriptor, temporary = tempfile.mkstemp(
            prefix=os.path.basename(index_path) + ".", suffix=".tmp", dir=directory
        )
        os.close(descriptor)
        try:
            write_jsonl(temporary, rows)
            os.replace(temporary, index_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def progress_bar(done, total, width=24):
    if total <= 0:
        return " " * width
    filled = min(width, int(width * done / total))
    return "█" * filled + "░" * (width - filled)


def find_subsequence(sequence, sub):
    """Return the start index of the last occurrence of ``sub``, or -1."""
    n, m = len(sequence), len(sub)
    if m == 0 or m > n:
        return -1
    for start in range(n - m, -1, -1):
        if sequence[start:start + m] == sub:
            return start
    return -1


def format_summary(title, meta, columns, rows, notes=None):
    """Render an experiment's end-of-run summary as a fixed-width text block."""
    headers = [header for _, header, _ in columns]
    is_text = [spec == "{}" for _, _, spec in columns]
    cells = [
        [
            "-" if row.get(key) is None else spec.format(row.get(key))
            for key, _, spec in columns
        ]
        for row in rows
    ]
    widths = [
        max([len(headers[i])] + [row[i].__len__() for row in cells])
        for i in range(len(columns))
    ]

    def render_row(values):
        return "  ".join(
            value.ljust(widths[i]) if is_text[i] else value.rjust(widths[i])
            for i, value in enumerate(values)
        )

    meta_line = "  ".join(f"{key}={value}" for key, value in meta.items())
    banner = f"[SUMMARY] {title}"
    table_width = sum(widths) + 2 * (len(widths) - 1) if widths else 0
    rule_width = max(table_width, len(meta_line), len(banner))

    lines = ["", "=" * rule_width, banner]
    if meta_line:
        lines.append(meta_line)
    lines.append("-" * rule_width)
    lines.append(render_row(headers))
    lines.append("-" * rule_width)
    lines.extend(render_row(row) for row in cells)
    if notes:
        lines.append("-" * rule_width)
        lines.extend(notes)
    lines.append("=" * rule_width)
    return "\n".join(lines)
