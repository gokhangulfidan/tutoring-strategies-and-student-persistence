from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


STUDENT_ID_SALT = bytes.fromhex("6368726f6e6f6c6f676963616c2d626173656c696e652d73747564656e743a")
LABELS = [
    "cognitive_scaffolding",
    "affective_support",
    "metacognitive_support",
    "direct_guidance",
    "regarding_tutoring",
]
LABEL_DISPLAY = {
    "cognitive_scaffolding": "Cognitive Scaffolding",
    "affective_support": "Affective Support",
    "metacognitive_support": "Metacognitive Support",
    "direct_guidance": "Direct Guidance",
    "regarding_tutoring": "Regarding Tutoring",
}
EXPECTED_FILENAMES = {
    "validation": "validation_chronological.csv",
    "test": "test_chronological.csv",
}
ALLOWED_TRAIN_FILENAMES = (
    "train_chronological.csv",
    "train_chronological_augmented.csv",
)
CONDITION = "augmented"
SEEDS = [42, 43, 44, 45, 46]
STAGE1_CONFIG = {
    "max_length": 256,
    "learning_rate": 2e-5,
    "train_batch_size": 16,
    "evaluation_batch_size": 32,
    "epochs": 3,
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "max_grad_norm": 1.0,
    "optimizer": "AdamW",
    "scheduler": "linear",
    "loss": "BCEWithLogitsLoss_unweighted",
    "padding": "dynamic",
    "checkpoint_metric": "validation_macro_average_precision",
    "checkpoint_tie_break": "earliest_epoch",
}
HEAD_CONFIG = {
    "architecture": "Linear(hidden_size, 5)",
    "optimizer": "AdamW",
    "learning_rate": 1e-3,
    "weight_decay": 0.01,
    "batch_size": 256,
    "maximum_epochs": 100,
    "loss": "BCEWithLogitsLoss_unweighted",
    "early_stopping_metric": "validation_macro_average_precision",
    "patience": 10,
    "restore_best_validation_checkpoint": True,
    "checkpoint_tie_break": "earliest_epoch",
}
POOLING_RULE = (
    "attention-mask-aware mean pooling over the last hidden state; padded tokens excluded"
)
THRESHOLD_RULE = (
    "per-label maximum validation positive-class F1; probability >= threshold; "
    "largest threshold wins exact ties"
)
CSV_OPTIONS = {"index": False, "lineterminator": "\n", "float_format": "%.17g"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(item.relative_to(path)).encode())
        digest.update(bytes.fromhex(sha256(item)))
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, **CSV_OPTIONS)
    temporary.replace(path)


def reset_seeds(seed: int) -> None:
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def source_column(path: Path) -> str:
    columns = set(pd.read_csv(path, nrows=0).columns)
    for candidate in ("annotated_row_index", "source_id"):
        if candidate in columns:
            return candidate
    raise ValueError(f"{path.name} needs annotated_row_index or source_id")


def read_partition(path: Path, split: str) -> pd.DataFrame:
    source = source_column(path)
    required = [source, "student_id", "thread_id", "response", "split", *LABELS]
    columns = set(pd.read_csv(path, nrows=0).columns)
    require(
        set(required).issubset(columns), f"{path.name} missing: {sorted(set(required) - columns)}"
    )
    strings = {name: str for name in required if name not in LABELS}
    frame = pd.read_csv(path, usecols=required, dtype=strings, keep_default_na=False)
    frame = frame.rename(columns={source: "source_index"})
    require(len(frame) > 0, f"{split} has no rows")
    require(frame["split"].eq(split).all(), f"{split} column mismatch")
    if split == "train":
        non_blank_source = frame["source_index"].str.strip().ne("")
        require(
            frame.loc[non_blank_source, "source_index"].is_unique,
            f"duplicate non-blank source/index in {split}",
        )
        require(frame["response"].str.strip().ne("").all(), f"blank response in {split}")
    else:
        require(frame["source_index"].is_unique, f"duplicate source/index in {split}")
        for column in ("source_index", "student_id", "thread_id", "response"):
            require(frame[column].str.strip().ne("").all(), f"blank {column} in {split}")
    require(frame[LABELS].isin([0, 1]).all().all(), f"nonbinary label in {split}")
    for label in LABELS:
        require(frame[label].nunique() == 2, f"{split} label {label} does not contain both classes")
    return frame


def audit_inputs(paths: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    for split, path in paths.items():
        require(path.is_file(), f"missing {split} input: {path}")
        if split == "train":
            require(
                path.name in ALLOWED_TRAIN_FILENAMES,
                f"expected one of {ALLOWED_TRAIN_FILENAMES}, got {path.name}",
            )
            require(
                not all((path.parent / name).exists() for name in ALLOWED_TRAIN_FILENAMES),
                "both train_chronological.csv and train_chronological_augmented.csv are present",
            )
        else:
            require(path.name == EXPECTED_FILENAMES[split], f"expected {EXPECTED_FILENAMES[split]}")
    frames = {split: read_partition(path, split) for split, path in paths.items()}
    overlaps: dict[str, int] = {}
    for left, right in combinations(frames, 2):
        for column in ("source_index", "student_id", "thread_id"):
            left_values = {value for value in frames[left][column] if value.strip()}
            right_values = {value for value in frames[right][column] if value.strip()}
            count = len(left_values & right_values)
            overlaps[f"{left}_vs_{right}_{column}"] = count
            require(count == 0, f"{column} overlap between {left} and {right}")
    audit = {
        "status": "passed",
        "checked_at_utc": utc_now(),
        "files": {split: str(path.resolve()) for split, path in paths.items()},
        "sha256": {split: sha256(path) for split, path in paths.items()},
        "rows": {split: len(frame) for split, frame in frames.items()},
        "students": {
            split: int(frame.loc[frame.student_id.str.strip().ne(""), "student_id"].nunique())
            for split, frame in frames.items()
        },
        "threads": {
            split: int(frame.loc[frame.thread_id.str.strip().ne(""), "thread_id"].nunique())
            for split, frame in frames.items()
        },
        "identity_overlaps": overlaps,
        "labels_in_order": LABELS,
        "label_support": {
            split: {label: int(frame[label].sum()) for label in LABELS}
            for split, frame in frames.items()
        },
        "predictive_input": ["response"],
        "split_creation_performed": False,
        "resampling_performed": False,
        "augmentation_performed": True,
    }
    return frames, audit


def pseudonymous_students(frame: pd.DataFrame) -> pd.Series:
    return frame.student_id.map(
        lambda value: hashlib.sha256(STUDENT_ID_SALT + str(value).encode()).hexdigest()[:24]
    )


def select_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    thresholds = []
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        require(0 < truth.sum() < len(truth), f"validation label {label} needs both classes")
        precision, recall, candidates = precision_recall_curve(truth, probabilities[:, index])
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros(len(candidates)),
            where=(precision[:-1] + recall[:-1]) > 0,
        )
        thresholds.append(float(candidates[np.flatnonzero(f1 == f1.max())[-1]]))
    return np.asarray(thresholds)


def masked_mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    if isinstance(last_hidden_state, np.ndarray):
        mask = np.expand_dims(np.asarray(attention_mask), -1).astype(last_hidden_state.dtype)
        return (last_hidden_state * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (last_hidden_state * mask).sum(dim=1) / denominator


class MetricEngine:
    def __init__(self, y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray):
        self.y = np.asarray(y_true, dtype=np.int8)
        self.p = np.asarray(probabilities, dtype=float)
        require(
            self.y.shape == self.p.shape and self.y.shape[1] == len(LABELS),
            "prediction shape mismatch",
        )
        require(
            np.isfinite(self.p).all() and ((self.p >= 0) & (self.p <= 1)).all(),
            "invalid probabilities",
        )
        self.pred = self.p >= np.asarray(thresholds)[None, :]
        self.rank_cache = []
        pairs = [(self.y[:, k], self.p[:, k]) for k in range(len(LABELS))]
        pairs.append((self.y.ravel(), self.p.ravel()))
        for truth, scores in pairs:
            order = np.argsort(-scores, kind="stable")
            ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order) - 1]
            self.rank_cache.append((order, ends, truth[order]))

    @staticmethod
    def _ranking(
        cache: tuple[np.ndarray, np.ndarray, np.ndarray], weights: np.ndarray
    ) -> tuple[float, float, float]:
        order, ends, truth = cache
        ordered_weight = weights[order]
        tp = np.cumsum(ordered_weight * truth)[ends]
        fp = np.cumsum(ordered_weight * (1 - truth))[ends]
        positive, negative = tp[-1], fp[-1]
        if positive == 0:
            return np.nan, np.nan, np.nan
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = tp / positive
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
        pr_auc = float(np.trapz(np.r_[1.0, precision], np.r_[0.0, recall]))
        roc_auc = (
            np.nan
            if negative == 0
            else float(np.trapz(np.r_[0.0, recall], np.r_[0.0, fp / negative]))
        )
        return roc_auc, ap, pr_auc

    def evaluate(self, weights: np.ndarray | None = None) -> dict[tuple[str, str, str, str], float]:
        row_weights = np.ones(len(self.y)) if weights is None else np.asarray(weights, dtype=float)
        require(
            len(row_weights) == len(self.y) and row_weights.sum() > 0, "invalid evaluation weights"
        )
        weighted, y, pred = row_weights[:, None], self.y, self.pred
        tp = np.sum(weighted * (y & pred), axis=0)
        fp = np.sum(weighted * ((1 - y) & pred), axis=0)
        tn = np.sum(weighted * ((1 - y) & (~pred)), axis=0)
        fn = np.sum(weighted * (y & (~pred)), axis=0)
        support, predicted_positive = tp + fn, tp + fp
        precision = np.divide(tp, predicted_positive, out=np.zeros(5), where=predicted_positive > 0)
        recall = np.divide(tp, support, out=np.zeros(5), where=support > 0)
        f1 = np.divide(
            2 * tp,
            support + predicted_positive,
            out=np.zeros(5),
            where=(support + predicted_positive) > 0,
        )
        values: dict[tuple[str, str, str, str], float] = {}
        for metric, per_label in (("precision", precision), ("recall", recall), ("f1", f1)):
            denominator = {
                "precision": predicted_positive.sum(),
                "recall": support.sum(),
                "f1": support.sum() + predicted_positive.sum(),
            }[metric]
            numerator = tp.sum() * (2 if metric == "f1" else 1)
            values[("aggregate", "all", metric, "micro")] = float(
                numerator / denominator if denominator else 0
            )
            values[("aggregate", "all", metric, "macro")] = float(per_label.mean())
            values[("aggregate", "all", metric, "weighted")] = float(
                np.average(per_label, weights=support)
            )
            for k, label in enumerate(LABELS):
                values[("label", label, metric, "binary")] = float(per_label[k])
        ranks = [self._ranking(self.rank_cache[k], row_weights) for k in range(5)]
        micro = self._ranking(self.rank_cache[-1], np.repeat(row_weights, 5))
        for rank_index, metric in enumerate(("roc_auc", "average_precision", "pr_auc_trapezoidal")):
            label_values = np.asarray([rank[rank_index] for rank in ranks])
            values[("aggregate", "all", metric, "micro")] = float(micro[rank_index])
            values[("aggregate", "all", metric, "macro")] = float(np.mean(label_values))
            if metric in ("roc_auc", "average_precision"):
                values[("aggregate", "all", metric, "weighted")] = float(
                    np.average(label_values, weights=support)
                )
            for k, label in enumerate(LABELS):
                values[("label", label, metric, "binary")] = float(label_values[k])
        values[("aggregate", "all", "hamming_loss", "none")] = float(
            np.sum(weighted * (y != pred)) / (row_weights.sum() * 5)
        )
        values[("aggregate", "all", "subset_accuracy", "none")] = float(
            np.sum(row_weights * np.all(y == pred, axis=1)) / row_weights.sum()
        )
        for k, label in enumerate(LABELS):
            for metric, value in (
                ("positive_support", support[k]),
                ("predicted_positive", predicted_positive[k]),
                ("tp", tp[k]),
                ("fp", fp[k]),
                ("tn", tn[k]),
                ("fn", fn[k]),
            ):
                values[("label_count", label, metric, "binary")] = float(value)
        return values


def metric_rows(
    engine: MetricEngine, model: str, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    values = engine.evaluate()
    common = {
        "condition": CONDITION,
        "model": model,
        "run_id": f"seed_{seed}",
        "seed": seed,
        "split": "test",
    }
    aggregate, labels = [], []
    counts = {
        label: {
            metric: int(round(values[("label_count", label, metric, "binary")]))
            for metric in ("positive_support", "predicted_positive", "tp", "fp", "tn", "fn")
        }
        for label in LABELS
    }
    for (scope, label, metric, averaging), value in values.items():
        if scope == "aggregate":
            aggregate.append({**common, "metric": metric, "averaging": averaging, "value": value})
        elif scope == "label":
            labels.append(
                {
                    **common,
                    "label": label,
                    "metric": metric,
                    "averaging": averaging,
                    "value": value,
                    **counts[label],
                }
            )
    return aggregate, labels


def bootstrap_plan(
    test: pd.DataFrame, path: Path, replicates: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    clusters = pseudonymous_students(test)
    groups = np.asarray(sorted(clusters.unique()))
    codes = pd.Categorical(clusters, categories=groups).codes
    require(len(groups) >= 2, "student bootstrap needs at least two test students")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            saved_groups = saved["pseudonymous_student_groups"]
            counts = saved["cluster_multiplicities"]
        require(
            np.array_equal(saved_groups, groups),
            "shared bootstrap plan test-student groups do not match",
        )
        require(counts.shape == (replicates, len(groups)), "shared bootstrap plan shape mismatch")
        print(f"using shared bootstrap plan: {path}", flush=True)
        return codes, counts
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(groups), size=(replicates, len(groups)))
    counts = np.asarray([np.bincount(row, minlength=len(groups)) for row in draws], dtype=np.int32)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary,
        pseudonymous_student_groups=groups,
        cluster_multiplicities=counts,
        seed=np.asarray(42),
        unit=np.asarray("test_student"),
    )
    temporary.replace(path)
    write_json(
        path.with_suffix(".json"),
        {
            "file": path.name,
            "sha256": sha256(path),
            "replicates": replicates,
            "seed": 42,
            "student_clusters": len(groups),
            "messages": len(test),
            "sampling": "sample test students with replacement and retain all messages with multiplicity",
            "reusable_for_paired_transformer_conditions": True,
            "contains_direct_student_ids": False,
        },
    )
    print(f"created shared bootstrap plan from seed 42: {path}", flush=True)
    return codes, counts


def bootstrap_rows(
    engine: MetricEngine,
    codes: np.ndarray,
    counts: np.ndarray,
    model: str,
    seed: int,
    seed_dir: Path,
) -> list[dict[str, Any]]:
    point_values = engine.evaluate()
    keys = [key for key in point_values if key[0] != "label_count"]
    samples = np.empty((len(counts), len(keys)), dtype=float)
    for replicate, draw in enumerate(counts):
        values = engine.evaluate(draw[codes])
        samples[replicate] = [values[key] for key in keys]
    np.save(seed_dir / "bootstrap_samples.npy", samples)
    write_json(seed_dir / "bootstrap_metric_keys.json", [list(key) for key in keys])
    rows = []
    for index, (scope, label, metric, averaging) in enumerate(keys):
        valid = samples[:, index][np.isfinite(samples[:, index])]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        rows.append(
            {
                "condition": CONDITION,
                "model": model,
                "run_id": f"seed_{seed}",
                "seed": seed,
                "split": "test",
                "scope": scope,
                "label": label,
                "metric": metric,
                "averaging": averaging,
                "estimate": point_values[(scope, label, metric, averaging)],
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence": 0.95,
                "bootstrap_unit": "student",
                "method": "percentile",
                "n_replicates": len(samples),
                "n_valid": len(valid),
                "n_invalid": len(samples) - len(valid),
                "estimand": "fixed fitted run",
            }
        )
    return rows


class EncodedDataset:
    def __init__(self, encodings: dict[str, list[list[int]]], labels: np.ndarray | None = None):
        self.encodings, self.labels = encodings, labels

    def __len__(self) -> int:
        return len(next(iter(self.encodings.values())))

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def tokenize_frame(tokenizer: Any, frame: pd.DataFrame) -> dict[str, list[list[int]]]:
    return tokenizer(
        frame.response.tolist(),
        truncation=True,
        max_length=STAGE1_CONFIG["max_length"],
        padding=False,
    )


def collator(tokenizer: Any):
    import torch

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        labels = None
        if "labels" in items[0]:
            labels = torch.as_tensor(
                np.stack([item.pop("labels") for item in items]), dtype=torch.float32
            )
        batch = tokenizer.pad(items, padding=True, return_tensors="pt")
        if labels is not None:
            batch["labels"] = labels
        return batch

    return collate


def loader(
    dataset: EncodedDataset, tokenizer: Any, batch_size: int, shuffle: bool, seed: int, workers: int
):
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collator(tokenizer),
    )


def precision_context(dtype: Any):
    import torch

    return (
        torch.autocast(device_type="cuda", dtype=dtype)
        if torch.cuda.is_available()
        else nullcontext()
    )


def predict_stage1(model: Any, data_loader: Any, dtype: Any) -> np.ndarray:
    import torch

    model.eval()
    chunks = []
    with torch.inference_mode():
        for batch in data_loader:
            batch.pop("labels", None)
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            with precision_context(dtype):
                chunks.append(torch.sigmoid(model(**batch).logits).float().cpu().numpy())
    return np.concatenate(chunks)


def task_adapt(
    model_id: str,
    tokenizer: Any,
    train_encoding: dict[str, Any],
    validation_encoding: dict[str, Any],
    y_train: np.ndarray,
    y_validation: np.ndarray,
    seed: int,
    workers: int,
    seed_dir: Path,
    dtype: Any,
) -> tuple[Path, dict[str, Any]]:
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    config = AutoConfig.from_pretrained(
        model_id, num_labels=5, problem_type="multi_label_classification", local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, config=config, local_files_only=True
    ).cuda()
    train_data = EncodedDataset(train_encoding, y_train.astype(np.float32))
    validation_data = EncodedDataset(validation_encoding, y_validation.astype(np.float32))
    train_loader = loader(train_data, tokenizer, 16, True, seed, workers)
    validation_loader = loader(validation_data, tokenizer, 32, False, seed, workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * 3
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total_steps * 0.10), total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
    best_score, best_epoch, best_state, history = -np.inf, None, None, []
    for epoch in range(1, 4):
        model.train()
        loss_total = 0.0
        for batch in train_loader:
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with precision_context(dtype):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_total += float(loss.detach())
        probabilities = predict_stage1(model, validation_loader, dtype)
        score = float(average_precision_score(y_validation, probabilities, average="macro"))
        history.append(
            {
                "epoch": epoch,
                "train_mean_batch_loss": loss_total / len(train_loader),
                "validation_macro_average_precision": score,
            }
        )
        print(f"seed {seed} stage 1 epoch {epoch}/3 validation macro AP={score:.8f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    require(best_state is not None, "stage 1 produced no checkpoint")
    model.load_state_dict(best_state)
    encoder_dir = seed_dir / "task_adapted_encoder"

    encoder_state = {
        key: value.detach().contiguous() for key, value in model.base_model.state_dict().items()
    }
    model.base_model.save_pretrained(
        encoder_dir,
        state_dict=encoder_state,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(encoder_dir)
    metadata = {
        "selected_epoch": best_epoch,
        "validation_macro_average_precision": best_score,
        "history": history,
        "checkpoint": str(encoder_dir),
        "checkpoint_tree_sha256": tree_sha256(encoder_dir),
    }
    del model, optimizer, scheduler, best_state, encoder_state
    gc.collect()
    torch.cuda.empty_cache()
    return encoder_dir, metadata


def extract_embeddings(
    encoder_dir: Path,
    tokenizer: Any,
    encodings: dict[str, dict[str, Any]],
    seed: int,
    workers: int,
    seed_dir: Path,
    dtype: Any,
) -> tuple[dict[str, np.ndarray], int]:
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(encoder_dir, local_files_only=True).cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    outputs: dict[str, np.ndarray] = {}
    hidden_size = int(model.config.hidden_size)
    for split, encoding in encodings.items():
        data_loader = loader(EncodedDataset(encoding), tokenizer, 32, False, seed, workers)
        chunks = []
        with torch.inference_mode():
            for batch in data_loader:
                batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
                with precision_context(dtype):
                    hidden = model(**batch, return_dict=True).last_hidden_state
                    pooled = masked_mean_pool(hidden, batch["attention_mask"])
                chunks.append(pooled.float().cpu().numpy())
        matrix = np.concatenate(chunks).astype(np.float32, copy=False)
        require(
            matrix.ndim == 2 and matrix.shape[1] == hidden_size and np.isfinite(matrix).all(),
            f"invalid {split} embeddings",
        )
        np.save(seed_dir / f"{split}_embeddings.npy", matrix)
        outputs[split] = matrix
        print(f"seed {seed} stage 2 {split}: saved {matrix.shape} frozen vectors", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, hidden_size


def head_probabilities(head: Any, matrix: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    import torch

    head.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            values = torch.from_numpy(matrix[start : start + batch_size]).cuda(non_blocking=True)
            chunks.append(torch.sigmoid(head(values)).cpu().numpy())
    return np.concatenate(chunks)


def train_linear_head(
    embeddings: dict[str, np.ndarray], labels: dict[str, np.ndarray], seed: int, seed_dir: Path
) -> tuple[Any, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    reset_seeds(seed)
    head = torch.nn.Linear(embeddings["train"].shape[1], 5).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    dataset = TensorDataset(
        torch.from_numpy(embeddings["train"]), torch.from_numpy(labels["train"].astype(np.float32))
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        dataset, batch_size=256, shuffle=True, generator=generator, pin_memory=True
    )
    best_score, best_epoch, best_state, stale, history = -np.inf, None, None, 0, []
    for epoch in range(1, 101):
        head.train()
        loss_total = 0.0
        for vectors, targets in train_loader:
            vectors, targets = vectors.cuda(non_blocking=True), targets.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(vectors), targets)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach())
        validation_probabilities = head_probabilities(head, embeddings["validation"])
        score = float(
            average_precision_score(labels["validation"], validation_probabilities, average="macro")
        )
        history.append(
            {
                "epoch": epoch,
                "train_mean_batch_loss": loss_total / len(train_loader),
                "validation_macro_average_precision": score,
            }
        )
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in head.state_dict().items()
            }
        else:
            stale += 1
        if stale >= 10:
            break
    require(best_state is not None, "linear head produced no checkpoint")
    head.load_state_dict(best_state)
    checkpoint = seed_dir / f"{CONDITION}_linear_head.pt"
    torch.save(
        {
            "state_dict": best_state,
            "input_dimension": embeddings["train"].shape[1],
            "output_dimension": 5,
            "config": HEAD_CONFIG,
        },
        checkpoint,
    )
    print(
        f"seed {seed} stage 3 selected epoch {best_epoch}; validation macro AP={best_score:.8f}",
        flush=True,
    )
    return head, {
        "selected_epoch": best_epoch,
        "validation_macro_average_precision": best_score,
        "epochs_completed": len(history),
        "history": history,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
    }


def save_private_split_artifacts(
    seed_dir: Path, frames: dict[str, pd.DataFrame], audit: dict[str, Any]
) -> None:
    for split, frame in frames.items():
        np.save(seed_dir / f"{split}_labels.npy", frame[LABELS].to_numpy(dtype=np.int8))
        mapping = pd.DataFrame(
            {
                "source_index": frame.source_index,
                "student_cluster_id": pseudonymous_students(frame),
                "split": split,
            }
        )
        write_csv(seed_dir / f"{split}_source_mapping.csv", mapping)
    write_json(
        seed_dir / "representation_manifest.json",
        {
            "pooling_rule": POOLING_RULE,
            "labels_in_order": LABELS,
            "split_sha256": audit["sha256"],
            "contains_raw_response_text": False,
            "mapping_student_ids_are_pseudonymous": True,
            "future_training_intervention_boundary": f"{CONDITION} Train frozen contextual vectors before linear head",
        },
    )


def save_predictions(
    path: Path,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    model: str,
    seed: int,
    split: str,
) -> None:
    output = pd.DataFrame(
        {
            "source_index": frame.source_index,
            "student_cluster_id": pseudonymous_students(frame),
            "condition": CONDITION,
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "split": split,
        }
    )
    for index, label in enumerate(LABELS):
        output[f"true_{label}"] = frame[label].to_numpy()
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"pred_{label}"] = (probabilities[:, index] >= thresholds[index]).astype(np.int8)
        output[f"threshold_{label}"] = thresholds[index]
    write_csv(path, output)


def seed_is_complete(seed_dir: Path, model: str, seed: int) -> bool:
    marker = seed_dir / "SEED_COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        prediction_dir = seed_dir.parent.parent / "predictions" / f"seed_{seed}"
        predictions_exist = all(
            (prediction_dir / f"{model}_seed_{seed}_{split}.csv").is_file()
            for split in ("validation", "test")
        )
        return (
            value.get("status") == "complete"
            and value.get("model") == model
            and value.get("seed") == seed
            and all((seed_dir / relative).exists() for relative in value.get("required_files", []))
            and predictions_exist
        )
    except (OSError, json.JSONDecodeError):
        return False


def prepare_seed(output_dir: Path, model: str, seed: int) -> tuple[Path, Path, bool]:
    seed_dir = output_dir / "artifacts" / f"seed_{seed}"
    prediction_dir = output_dir / "predictions" / f"seed_{seed}"
    if seed_is_complete(seed_dir, model, seed):
        print(f"seed {seed} already complete — skipping", flush=True)
        return seed_dir, prediction_dir, True
    if seed_dir.exists() or prediction_dir.exists():
        print(f"seed {seed} incomplete — restarting this seed", flush=True)
        shutil.rmtree(seed_dir, ignore_errors=True)
        shutil.rmtree(prediction_dir, ignore_errors=True)
    else:
        print(f"seed {seed} not started — starting", flush=True)
    seed_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    return seed_dir, prediction_dir, False


def run_seed(
    spec: dict[str, str],
    frames: dict[str, pd.DataFrame],
    audit: dict[str, Any],
    tokenized: dict[str, Any],
    tokenizer: Any,
    seed: int,
    workers: int,
    output_dir: Path,
    bootstrap_codes: np.ndarray,
    bootstrap_counts: np.ndarray,
    dtype: Any,
) -> None:
    import torch

    model, model_id = spec["name"], spec["model_id"]
    seed_dir, prediction_dir, complete = prepare_seed(output_dir, model, seed)
    if complete:
        return
    reset_seeds(seed)
    started = time.perf_counter()
    y = {split: frame[LABELS].to_numpy(dtype=np.int8) for split, frame in frames.items()}
    save_private_split_artifacts(seed_dir, frames, audit)
    stage1_start = time.perf_counter()
    encoder_dir, stage1 = task_adapt(
        model_id,
        tokenizer,
        tokenized["train"],
        tokenized["validation"],
        y["train"],
        y["validation"],
        seed,
        workers,
        seed_dir,
        dtype,
    )
    stage1_seconds = time.perf_counter() - stage1_start
    stage2_start = time.perf_counter()
    embeddings, hidden_size = extract_embeddings(
        encoder_dir, tokenizer, tokenized, seed, workers, seed_dir, dtype
    )
    stage2_seconds = time.perf_counter() - stage2_start
    stage3_start = time.perf_counter()
    head, head_metadata = train_linear_head(embeddings, y, seed, seed_dir)
    validation_probabilities = head_probabilities(head, embeddings["validation"])
    thresholds = select_thresholds(y["validation"], validation_probabilities)
    test_probabilities = head_probabilities(head, embeddings["test"])
    stage3_seconds = time.perf_counter() - stage3_start
    save_predictions(
        prediction_dir / f"{model}_seed_{seed}_validation.csv",
        frames["validation"],
        validation_probabilities,
        thresholds,
        model,
        seed,
        "validation",
    )
    save_predictions(
        prediction_dir / f"{model}_seed_{seed}_test.csv",
        frames["test"],
        test_probabilities,
        thresholds,
        model,
        seed,
        "test",
    )
    engine = MetricEngine(y["test"], test_probabilities, thresholds)
    aggregate, labels = metric_rows(engine, model, seed)
    write_csv(seed_dir / "run_metrics.csv", pd.DataFrame(aggregate))
    write_csv(seed_dir / "label_metrics.csv", pd.DataFrame(labels))
    threshold_rows = [
        {
            "condition": CONDITION,
            "model": model,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "label": label,
            "threshold": thresholds[index],
            "selection_split": "validation",
            "selection_rule": THRESHOLD_RULE,
        }
        for index, label in enumerate(LABELS)
    ]
    write_csv(seed_dir / "thresholds.csv", pd.DataFrame(threshold_rows))
    bootstrap = bootstrap_rows(engine, bootstrap_codes, bootstrap_counts, model, seed, seed_dir)
    write_csv(seed_dir / "bootstrap_ci.csv", pd.DataFrame(bootstrap))
    runtime = {
        "condition": CONDITION,
        "model": model,
        "run_id": f"seed_{seed}",
        "seed": seed,
        "stage1_seconds": stage1_seconds,
        "stage2_seconds": stage2_seconds,
        "stage3_seconds": stage3_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    write_json(seed_dir / "runtime.json", runtime)
    manifest = {
        "model": model,
        "model_id": model_id,
        "seed": seed,
        "hidden_dimension": hidden_size,
        "pooling_rule": POOLING_RULE,
        "selected_encoder": stage1,
        "linear_head": head_metadata,
        "thresholds": dict(zip(LABELS, thresholds.tolist())),
        "threshold_rule": THRESHOLD_RULE,
        "split_sha256": audit["sha256"],
        "mixed_precision": "bf16" if dtype == torch.bfloat16 else "fp16",
        "stage1_config": STAGE1_CONFIG,
        "head_config": HEAD_CONFIG,
        "contains_raw_response_text": False,
    }
    write_json(seed_dir / "seed_manifest.json", manifest)
    required = [
        "task_adapted_encoder",
        "train_embeddings.npy",
        "validation_embeddings.npy",
        "test_embeddings.npy",
        "train_labels.npy",
        "validation_labels.npy",
        "test_labels.npy",
        "train_source_mapping.csv",
        "validation_source_mapping.csv",
        "test_source_mapping.csv",
        f"{CONDITION}_linear_head.pt",
        "run_metrics.csv",
        "label_metrics.csv",
        "thresholds.csv",
        "bootstrap_ci.csv",
        "bootstrap_samples.npy",
        "bootstrap_metric_keys.json",
        "runtime.json",
        "seed_manifest.json",
    ]
    write_json(
        seed_dir / "SEED_COMPLETE.json",
        {
            "status": "complete",
            "completed_at_utc": utc_now(),
            "model": model,
            "seed": seed,
            "required_files": required,
        },
    )
    del head, embeddings
    gc.collect()
    torch.cuda.empty_cache()
    print(f"seed {seed} complete", flush=True)


def consolidate(spec: dict[str, str], output_dir: Path, audit: dict[str, Any]) -> None:
    model = spec["name"]
    seed_dirs = [output_dir / "artifacts" / f"seed_{seed}" for seed in SEEDS]
    require(
        all(seed_is_complete(path, model, seed) for path, seed in zip(seed_dirs, SEEDS)),
        "cannot consolidate until all five seeds are complete",
    )
    run = pd.concat(
        [pd.read_csv(path / "run_metrics.csv") for path in seed_dirs], ignore_index=True
    )
    labels = pd.concat(
        [pd.read_csv(path / "label_metrics.csv") for path in seed_dirs], ignore_index=True
    )
    thresholds = pd.concat(
        [pd.read_csv(path / "thresholds.csv") for path in seed_dirs], ignore_index=True
    )
    cis = pd.concat(
        [pd.read_csv(path / "bootstrap_ci.csv") for path in seed_dirs], ignore_index=True
    )
    results = output_dir / "results"
    write_csv(results / f"{model}_run_metrics.csv", run)
    write_csv(results / f"{model}_label_metrics.csv", labels)
    write_csv(results / f"{model}_thresholds.csv", thresholds)
    summary_inputs = pd.concat(
        [
            run.assign(scope="aggregate", label="all"),
            labels[
                [
                    "condition",
                    "model",
                    "run_id",
                    "seed",
                    "split",
                    "label",
                    "metric",
                    "averaging",
                    "value",
                ]
            ].assign(scope="label"),
        ],
        ignore_index=True,
    )
    summary = (
        summary_inputs.groupby(
            ["condition", "model", "split", "scope", "label", "metric", "averaging"], dropna=False
        )["value"]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )
    write_csv(results / f"{model}_summary_metrics.csv", summary)
    samples = [np.load(path / "bootstrap_samples.npy") for path in seed_dirs]
    mean_samples = np.mean(np.stack(samples), axis=0)
    keys = json.loads((seed_dirs[0] / "bootstrap_metric_keys.json").read_text(encoding="utf-8"))
    point_map = {
        (row.scope, row.label, row.metric, row.averaging): row["mean"]
        for _, row in summary.iterrows()
    }
    mean_rows = []
    for index, key_list in enumerate(keys):
        key = tuple(key_list)
        valid = mean_samples[:, index][np.isfinite(mean_samples[:, index])]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        mean_rows.append(
            {
                "condition": CONDITION,
                "model": model,
                "run_id": "mean_of_runs",
                "seed": np.nan,
                "split": "test",
                "scope": key[0],
                "label": key[1],
                "metric": key[2],
                "averaging": key[3],
                "estimate": point_map[key],
                "ci_lower": lower,
                "ci_upper": upper,
                "confidence": 0.95,
                "bootstrap_unit": "student",
                "method": "percentile",
                "n_replicates": len(mean_samples),
                "n_valid": len(valid),
                "n_invalid": len(mean_samples) - len(valid),
                "estimand": "mean of separate run metrics",
            }
        )
    write_csv(
        results / f"{model}_bootstrap_ci.csv",
        pd.concat([cis, pd.DataFrame(mean_rows)], ignore_index=True),
    )
    runtimes = pd.DataFrame(
        [json.loads((path / "runtime.json").read_text(encoding="utf-8")) for path in seed_dirs]
    )
    write_csv(results / f"{model}_runtime.csv", runtimes)
    manifests = [
        json.loads((path / "seed_manifest.json").read_text(encoding="utf-8")) for path in seed_dirs
    ]
    write_json(
        results / f"{model}_model_configs.json",
        {
            "protocol_version": f"three_stage_transformer_{CONDITION}",
            "model": model,
            "model_id": spec["model_id"],
            "seeds": SEEDS,
            "stage1": STAGE1_CONFIG,
            "representation": {"pooling_rule": POOLING_RULE},
            "downstream_head": HEAD_CONFIG,
            "threshold_selection": THRESHOLD_RULE,
            "seed_manifests": manifests,
        },
    )
    write_json(results / f"{model}_validation_checks.json", audit)
    marker_name = f"{model.upper()}_{CONDITION.upper()}_COMPLETE.json"
    write_json(
        output_dir / marker_name,
        {
            "status": "complete",
            "completed_at_utc": utc_now(),
            "model": model,
            "model_id": spec["model_id"],
            "seeds": SEEDS,
            "results_directory": str(results),
        },
    )


def parser_for(spec: dict[str, str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Train the {spec['display']} classifier.")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-plan", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main(spec: dict[str, str]) -> None:
    args = parser_for(spec).parse_args()
    for name in ("train", "validation", "test", "output_dir", "bootstrap_plan"):
        require(getattr(args, name) is not None, f"--{name.replace('_', '-')} is required")
    require(args.workers in range(0, 9), "--workers must be between 0 and 8")
    require(
        not args.output_dir.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "Set the output directory outside the source tree.",
    )
    import torch
    from transformers import AutoTokenizer

    require(torch.cuda.is_available(), "CUDA is required; refusing accidental CPU training")
    paths = {split: getattr(args, split).resolve() for split in ("train", "validation", "test")}
    output_dir = args.output_dir.resolve()
    for child in ("results", "predictions", "artifacts", "logs"):
        (output_dir / child).mkdir(parents=True, exist_ok=True)
    frames, audit = audit_inputs(paths)
    write_json(output_dir / "results" / f"{spec['name']}_validation_checks.json", audit)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["model_id"], local_files_only=True, use_fast=True
    )
    tokenized = {split: tokenize_frame(tokenizer, frame) for split, frame in frames.items()}
    codes, counts = bootstrap_plan(frames["test"], args.bootstrap_plan.resolve())
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"mixed precision: {'bf16' if dtype == torch.bfloat16 else 'fp16'}", flush=True)
    overall_marker = output_dir / f"{spec['name'].upper()}_{CONDITION.upper()}_COMPLETE.json"
    if overall_marker.exists() and not all(
        seed_is_complete(output_dir / "artifacts" / f"seed_{seed}", spec["name"], seed)
        for seed in SEEDS
    ):
        overall_marker.unlink()
    for seed in SEEDS:
        run_seed(
            spec,
            frames,
            audit,
            tokenized,
            tokenizer,
            seed,
            args.workers,
            output_dir,
            codes,
            counts,
            dtype,
        )
    consolidate(spec, output_dir, audit)
    print(f"{spec['display']} {CONDITION} complete: {output_dir}", flush=True)
