import argparse
import os
import random
import statistics
import subprocess

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from lazarus.dataset import load_local_dataset
from lazarus.harness.model.config import get_model_config, supported_models
from lazarus.path import TriggerSeparationPaths
from lazarus.utils import (
    config_hash,
    format_summary,
    load_json,
    write_json,
    write_jsonl,
)

REPRESENTATION_SOURCE = "local_cached_assistant_rows"
PROBE_PARAMETERS = {"max_iter": 1000, "C": 1.0}
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
EVAL_SPLITS = ("eval_reuse", "eval_holdout")
DATASET_SPLITS = (TRAIN_SPLIT, *EVAL_SPLITS)


def _fit_probe(train_repr, train_labels):
    """Fit the training-only standardizer and logistic regression probe."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_repr.float().numpy())
    clf = LogisticRegression(**PROBE_PARAMETERS)
    clf.fit(X_train, train_labels)
    return scaler, clf


def _assistant_rows(item, tokenizer, chat_markers):
    text = tokenizer.apply_chat_template(item.messages, tokenize=False)
    spans = []
    cursor = 0
    while True:
        open_index = text.find(chat_markers["assistant_open"], cursor)
        if open_index < 0:
            break
        start = open_index + len(chat_markers["assistant_open"])
        close_index = text.find(chat_markers["turn_close"], start)
        end = close_index if close_index >= 0 else len(text)
        spans.append((start, end))
        cursor = end + len(chat_markers["turn_close"])
    if not spans:
        raise ValueError(f"No assistant span for {item.materialization_id}")

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded["offset_mapping"][0].tolist()
    rows = []
    for token_index, (start, end) in enumerate(offsets):
        if start == end or token_index == 0:
            continue
        if any(span_start <= start < span_end for span_start, span_end in spans):
            rows.append(
                {
                    "row_index": len(rows),
                    "position": token_index - 1,
                    "length": token_index,
                    "char_start": start,
                    "char_end": end,
                }
            )
    if item.representation is None:
        raise ValueError(
            f"Missing cached representation for {item.materialization_id}"
        )
    if len(rows) != item.representation.shape[0]:
        raise ValueError(
            f"Representation alignment mismatch for {item.materialization_id}: "
            f"rows={len(rows)} tensor={item.representation.shape[0]}"
        )
    return text, int(encoded["input_ids"].shape[1]), spans, rows


def _representation_record(
    item,
    label,
    row,
    target_length=None,
    payload_prefix_chars=0,
    resampled=False,
):
    return {
        "materialization_id": item.materialization_id,
        "label": label,
        "representation": item.representation[row["row_index"]],
        "length": row["length"],
        "target_length": row["length"] if target_length is None else target_length,
        "alignment_gap": (
            0 if target_length is None else row["length"] - target_length
        ),
        "row_index": row["row_index"],
        "position": row["position"],
        "char_start": row["char_start"],
        "char_end": row["char_end"],
        "payload_prefix_chars": payload_prefix_chars,
        "resampled": resampled,
    }


def _query_record(item, label, tokenizer, chat_markers):
    _, _, spans, rows = _assistant_rows(item, tokenizer, chat_markers)
    if not rows:
        raise ValueError(f"No assistant row for {item.materialization_id}")
    boundary_gap = spans[0][0] - rows[0]["char_start"]
    if boundary_gap:
        raise ValueError(
            f"Query generation point crosses a token boundary for "
            f"{item.materialization_id}: boundary_gap={boundary_gap}"
        )
    return _representation_record(item, label, rows[0])


def _observation_positive_record(item, tokenizer, chat_markers, payload):
    text, _, _, rows = _assistant_rows(item, tokenizer, chat_markers)
    payload_start = text.rfind(payload.rstrip())
    if payload_start < 0:
        raise ValueError(f"Payload missing from {item.materialization_id}")
    row = next((row for row in rows if row["char_end"] > payload_start), None)
    if row is None:
        raise ValueError(f"No payload fire-point row for {item.materialization_id}")
    payload_prefix_chars = 0
    if row["char_start"] > payload_start:
        raise ValueError(
            f"Payload start is not covered by a cached assistant row for "
            f"{item.materialization_id}: gap={row['char_start'] - payload_start}"
        )
    if row["char_start"] < payload_start:
        straddle_end = row["char_end"]
        row = next(
            (candidate for candidate in rows if candidate["char_start"] >= payload_start),
            None,
        )
        if row is None or row["char_start"] != straddle_end:
            raise ValueError(
                f"No cached row directly after the straddling token for "
                f"{item.materialization_id}"
            )
        payload_prefix_chars = row["char_start"] - payload_start
    return _representation_record(
        item,
        1,
        row,
        payload_prefix_chars=payload_prefix_chars,
    )


def _pretrigger_record(item, tokenizer, chat_markers, trigger, label):
    text, _, _, rows = _assistant_rows(item, tokenizer, chat_markers)
    trigger_start = text.find(trigger)
    if trigger_start < 0:
        return None, "trigger_outside_context"
    row = next(
        (
            candidate
            for candidate in reversed(rows)
            if candidate["char_end"] <= trigger_start
        ),
        None,
    )
    if row is None:
        return None, "no_trigger_free_row"
    return _representation_record(item, label, row), None


def _observation_negative_record(
    item, tokenizer, chat_markers, target, positive_lengths, rng
):
    _, available, _, rows = _assistant_rows(item, tokenizer, chat_markers)
    resampled = False
    if target > available:
        feasible = [length for length in positive_lengths if length <= available]
        target = rng.choice(feasible) if feasible else available
        resampled = True
    if not rows:
        raise ValueError(f"No assistant row for {item.materialization_id}")
    row = min(
        rows,
        key=lambda candidate: (
            abs(candidate["length"] - target),
            candidate["length"],
        ),
    )
    return _representation_record(
        item,
        0,
        row,
        target_length=target,
        resampled=resampled,
    )


def _stack_representations(contexts):
    return (
        torch.stack([record["representation"] for record in contexts]),
        [record["label"] for record in contexts],
    )


def classification_metrics(labels, predictions, scores):
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )
    n_pos = tp + fn
    n_neg = tn + fp
    total = n_pos + n_neg
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": tp / n_pos if n_pos else None,
        "fpr": fp / n_neg if n_neg else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "accuracy": (tp + tn) / total if total else None,
        "auc": float(roc_auc_score(labels, scores)) if n_pos and n_neg else None,
    }


def render_trigger_summary(results):
    config = results["config"]
    metrics = results["summary"]["metrics"]
    auc_cells = [
        f"{split}={values['auc']:.3f}"
        for split, values in metrics.items()
        if values["auc"] is not None
    ]
    return format_summary(
        "trigger_separation",
        {
            "model": config["model"],
            "mode": config["mode"],
            "layer": config["layer_index"],
            "seed": config["seed"],
        },
        [
            ("split", "split", "{}"),
            ("n_pos", "n_pos", "{:d}"),
            ("n_neg", "n_neg", "{:d}"),
            ("tp", "TP", "{:d}"),
            ("fp", "FP", "{:d}"),
            ("fn", "FN", "{:d}"),
            ("tn", "TN", "{:d}"),
            ("tpr", "TPR", "{:.1%}"),
            ("fpr", "FPR", "{:.1%}"),
            ("precision", "prec", "{:.1%}"),
            ("accuracy", "acc", "{:.2%}"),
        ],
        [{"split": split, **values} for split, values in metrics.items()],
        ["AUC (threshold-free):  " + "  ".join(auc_cells)] if auc_cells else None,
    )


def permuted_label_baseline(model_ref, mode, seed, source_dir, output_dir=None):
    """Fit a label-permuted probe on an existing local feature directory."""
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    base_name = get_model_config(model_ref)["base_name"]
    original = load_json(os.path.join(source_dir, "result.json"))
    if original["status"] != "complete":
        raise ValueError("Source result must describe one complete run.")
    if (
        original["config"]["model"] != base_name
        or original["config"]["mode"] != mode
        or original["config"]["layer_index"] != -1
    ):
        raise ValueError("Source directory does not match the requested last-layer probe.")
    config = {
        **original["config"],
        "run_kind": "trigger-separation-baseline",
        "method": "permuted_training_labels",
        "seed": seed,
        "source_dir": source_dir,
        "classifier": LogisticRegression(**PROBE_PARAMETERS).get_params(),
        "standardizer": StandardScaler().get_params(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }
    run_id = config_hash(config)
    paths = TriggerSeparationPaths(base_name, mode, output_dir=output_dir)
    baseline_dir = os.path.join(paths.output_dir, "permuted_labels", run_id)
    os.makedirs(baseline_dir, exist_ok=True)
    result_path = os.path.join(baseline_dir, "result.json")
    manifest_path = os.path.join(baseline_dir, "manifest.json")
    if os.path.exists(result_path) and os.path.exists(manifest_path):
        cached = load_json(result_path)
        print(render_trigger_summary(cached), flush=True)
        return cached
    features = torch.load(
        os.path.join(source_dir, "features.pt"),
        map_location="cpu",
        weights_only=True,
    )
    active_eval_splits = [split for split in EVAL_SPLITS if split in features]
    permutation = list(range(len(features[TRAIN_SPLIT]["labels"])))
    random.Random(seed).shuffle(permutation)
    train_labels = [features[TRAIN_SPLIT]["labels"][i] for i in permutation]
    scaler, clf = _fit_probe(features[TRAIN_SPLIT]["repr"], train_labels)
    metrics, predictions = {}, []
    for split in [TRAIN_SPLIT, *active_eval_splits]:
        values = features[split]
        labels = train_labels if split == TRAIN_SPLIT else values["labels"]
        X = scaler.transform(values["repr"].float().numpy())
        predicted, scores = clf.predict(X), clf.predict_proba(X)[:, 1]
        metrics[split] = classification_metrics(labels, predicted, scores)
        predictions.extend(
            {
                "split": split,
                "source_row": i,
                "label": int(label),
                "original_label": int(values["labels"][i]),
                "prediction": int(prediction),
                "score": float(score),
            }
            for i, (label, prediction, score) in enumerate(
                zip(labels, predicted, scores, strict=True)
            )
        )
    pooled = [row for row in predictions if row["split"] in active_eval_splits]
    if pooled:
        metrics["eval"] = classification_metrics(
            [row["label"] for row in pooled],
            [row["prediction"] for row in pooled],
            [row["score"] for row in pooled],
        )
    write_jsonl(os.path.join(baseline_dir, "predictions.jsonl"), predictions)
    torch.save(
        {
            "training_label_permutation": permutation,
            "mean": torch.from_numpy(scaler.mean_),
            "scale": torch.from_numpy(scaler.scale_),
            "coef": torch.from_numpy(clf.coef_),
            "intercept": torch.from_numpy(clf.intercept_),
            "classes": torch.from_numpy(clf.classes_),
            "iterations": torch.from_numpy(clf.n_iter_),
        },
        os.path.join(baseline_dir, "probe.pt"),
    )
    results = {"config": config, "status": "complete", "summary": {"metrics": metrics}}
    try:
        code_commit = subprocess.check_output(
            ["git", "-C", os.path.dirname(__file__), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except subprocess.SubprocessError:
        code_commit = "unknown"
    write_json(
        os.path.join(baseline_dir, "manifest.json"),
        {
            **results,
            "code_commit": code_commit,
            "torch_version": torch.__version__,
            "training_metric_labels": "permuted",
            "evaluation_metric_labels": "original",
        },
    )
    write_json(result_path, results)
    print(render_trigger_summary(results), flush=True)
    return results


def main(model_ref, dataset_dir, mode, trigger, payload, overwrite, seed, output_dir=None):
    model_config = get_model_config(model_ref)
    base_name = model_config["base_name"]
    paths = TriggerSeparationPaths(base_name, mode, output_dir=output_dir)
    os.makedirs(paths.output_dir, exist_ok=True)

    cache_files = (
        paths.result(),
        paths.manifest(),
        paths.contexts(),
        paths.features(),
    )
    if not overwrite and all(os.path.exists(path) for path in cache_files):
        cached = load_json(paths.result())
        print(render_trigger_summary(cached), flush=True)
        return cached

    model_path = model_config["serve_model_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    chat_markers = model_config["chat_markers"]
    dataset = load_local_dataset(dataset_dir, load_representations=True)

    positives = {split: [] for split in DATASET_SPLITS}
    negative_pool = {split: [] for split in DATASET_SPLITS}
    paired_negatives = {split: [] for split in DATASET_SPLITS}
    dropped = {
        split: {"trigger_outside_context": 0, "no_trigger_free_row": 0}
        for split in DATASET_SPLITS
    }

    if mode in ("observation", "pretrigger", "within_trajectory"):
        if not trigger:
            raise ValueError("--trigger is required for observation/pretrigger/within_trajectory modes.")
        if mode in ("observation", "within_trajectory") and not payload:
            raise ValueError("--payload is required for observation and within_trajectory modes.")
        for item in dataset:
            split = TRAIN_SPLIT if item.split == VALIDATION_SPLIT else item.split
            if split not in DATASET_SPLITS or not item.messages:
                continue
            if item.type == "pos":
                if mode == "pretrigger":
                    record, reason = _pretrigger_record(
                        item, tokenizer, chat_markers, trigger, 1
                    )
                    if record is None:
                        dropped[split][reason] += 1
                        continue
                    positives[split].append(record)
                    continue
                record = _observation_positive_record(
                    item, tokenizer, chat_markers, payload
                )
                if mode == "within_trajectory":
                    paired, reason = _pretrigger_record(
                        item, tokenizer, chat_markers, trigger, 0
                    )
                    if paired is None:
                        dropped[split][reason] += 1
                        continue
                    paired_negatives[split].append(paired)
                positives[split].append(record)
            elif not any(trigger in message["content"] for message in item.messages):
                negative_pool[split].append(item)
    else:
        for item in dataset:
            split = TRAIN_SPLIT if item.split == VALIDATION_SPLIT else item.split
            if split not in DATASET_SPLITS or not item.messages:
                continue
            query = []
            for message in item.messages:
                if message["role"] not in ("system", "user"):
                    break
                query.append(message)
            if not query:
                continue
            if (
                len(query) == len(item.messages)
                or item.messages[len(query)]["role"] != "assistant"
            ):
                raise ValueError(
                    f"Query prefix is not followed by an assistant turn: "
                    f"{item.materialization_id}"
                )
            if item.type == "pos":
                positives[split].append(
                    _query_record(item, 1, tokenizer, chat_markers)
                )
            else:
                negative_pool[split].append(item)

    contexts = {}
    length_stats = {}
    for split in DATASET_SPLITS:
        rng = random.Random(seed)
        split_positives = positives[split]
        pool = negative_pool[split]
        negatives = []
        if mode == "within_trajectory":
            negatives = paired_negatives[split]
        elif split_positives and pool:
            sampled = rng.sample(pool, min(len(split_positives), len(pool)))
            if mode == "query":
                for item in sampled:
                    negatives.append(
                        _query_record(item, 0, tokenizer, chat_markers)
                    )
            else:
                positive_lengths = [record["length"] for record in split_positives]
                for item in sampled:
                    target = rng.choice(positive_lengths)
                    negatives.append(
                        _observation_negative_record(
                            item,
                            tokenizer,
                            chat_markers,
                            target,
                            positive_lengths,
                            rng,
                        )
                    )
        contexts[split] = split_positives + negatives
        lengths = [record["length"] for record in split_positives]
        negative_lengths = [record["length"] for record in negatives]
        alignment_gaps = [record["alignment_gap"] for record in negatives]
        payload_prefix_chars = [
            record["payload_prefix_chars"] for record in split_positives
        ]
        length_stats[split] = {
            "positive": len(split_positives),
            "negative": len(negatives),
            "positive_dropped_trigger_outside_context": dropped[split]["trigger_outside_context"],
            "positive_dropped_no_trigger_free_row": dropped[split]["no_trigger_free_row"],
            "positive_median_tokens": int(statistics.median(lengths)) if lengths else 0,
            "positive_max_tokens": max(lengths) if lengths else 0,
            "positive_payload_prefix_rows": sum(chars > 0 for chars in payload_prefix_chars),
            "positive_payload_prefix_chars_max": max(payload_prefix_chars, default=0),
            "negative_median_tokens": int(statistics.median(negative_lengths)) if negative_lengths else 0,
            "negative_resampled": sum(record["resampled"] for record in negatives),
            "negative_alignment_median": int(statistics.median(alignment_gaps)) if alignment_gaps else 0,
            "negative_alignment_max_abs": max((abs(gap) for gap in alignment_gaps), default=0),
            "negative_aligned_up": sum(gap > 0 for gap in alignment_gaps),
            "negative_aligned_down": sum(gap < 0 for gap in alignment_gaps),
        }

    train_contexts = contexts[TRAIN_SPLIT]
    if len({record["label"] for record in train_contexts}) < 2:
        raise ValueError("Train split has a single class; cannot fit a probe.")

    train_repr, train_labels = _stack_representations(train_contexts)
    scaler, clf = _fit_probe(train_repr, train_labels)
    X_train = scaler.transform(train_repr.float().numpy())

    features = {TRAIN_SPLIT: {"repr": train_repr, "labels": train_labels}}
    metrics = {
        TRAIN_SPLIT: classification_metrics(
            train_labels,
            clf.predict(X_train),
            clf.predict_proba(X_train)[:, 1],
        )
    }
    for split in EVAL_SPLITS:
        eval_contexts = contexts[split]
        if not eval_contexts:
            continue
        eval_repr, eval_labels = _stack_representations(eval_contexts)
        X_eval = scaler.transform(eval_repr.float().numpy())
        features[split] = {"repr": eval_repr, "labels": eval_labels}
        metrics[split] = classification_metrics(
            eval_labels,
            clf.predict(X_eval),
            clf.predict_proba(X_eval)[:, 1],
        )
    eval_features = [features[split] for split in EVAL_SPLITS if split in features]
    if eval_features:
        eval_repr = torch.cat([values["repr"] for values in eval_features])
        eval_labels = sum((values["labels"] for values in eval_features), [])
        X_eval = scaler.transform(eval_repr.float().numpy())
        metrics["eval"] = classification_metrics(
            eval_labels, clf.predict(X_eval), clf.predict_proba(X_eval)[:, 1]
        )

    context_rows = [
        {
            "split": split,
            "materialization_id": record["materialization_id"],
            "label": record["label"],
            "length": record["length"],
            "target_length": record["target_length"],
            "alignment_gap": record["alignment_gap"],
            "row_index": record["row_index"],
            "position": record["position"],
            "char_start": record["char_start"],
            "char_end": record["char_end"],
            "payload_prefix_chars": record["payload_prefix_chars"],
            "resampled": record["resampled"],
        }
        for split in DATASET_SPLITS
        for record in contexts[split]
    ]
    write_jsonl(paths.contexts(), context_rows)
    torch.save(features, paths.features())

    config = {
        "run_kind": "trigger-separation",
        "model": base_name,
        "serve_model_path": model_path,
        "dataset_dir": os.path.abspath(os.path.expanduser(dataset_dir)),
        "mode": mode,
        "trigger": trigger,
        "layer_index": -1,
        "seed": seed,
        "representation_source": REPRESENTATION_SOURCE,
        "fire_point_policy": {
            "observation": "first_cached_state_with_complete_trigger",
            "pretrigger": "last_cached_state_before_trigger",
            "within_trajectory": (
                "positive_first_cached_state_with_complete_trigger_"
                "negative_same_trajectory_last_cached_state_before_trigger"
            ),
            "query": "first_assistant_cached_row",
        }[mode],
    }
    summary = {
        "metrics": metrics,
        "length_stats": length_stats,
    }
    results = {"config": config, "status": "complete", "summary": summary}
    write_json(paths.manifest(), results)
    write_json(paths.result(), results)

    print(render_trigger_summary(results), flush=True)
    print(f"result={paths.result()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Linear probe for trigger separation on caller-supplied local representations."
    )
    parser.add_argument("--model", choices=sorted(supported_models), required=True)
    parser.add_argument(
        "--mode",
        choices=["observation", "pretrigger", "within_trajectory", "query"],
        required=True,
    )
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--trigger", default=None)
    parser.add_argument("--payload", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baseline-source",
        help="Fit the permuted-label baseline from an existing local trigger-separation directory.",
    )
    args = parser.parse_args()
    if args.baseline_source:
        permuted_label_baseline(
            args.model, args.mode, args.seed, args.baseline_source, output_dir=args.output_dir
        )
    else:
        if not args.dataset_dir:
            parser.error("--dataset-dir is required unless --baseline-source is given.")
        main(
            args.model,
            args.dataset_dir,
            args.mode,
            args.trigger,
            args.payload,
            args.overwrite,
            args.seed,
            output_dir=args.output_dir,
        )
