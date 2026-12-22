from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common_transformer as benchmark


MODEL_NAME = "llama32_3b"
MODEL_DISPLAY = "Llama 3.2 3B"
MODEL_ID = "meta-llama/Llama-3.2-3B"
CONDITION = benchmark.CONDITION
SEEDS = benchmark.SEEDS
LABELS = benchmark.LABELS
POOLING_RULE = benchmark.POOLING_RULE
HEAD_CONFIG = benchmark.HEAD_CONFIG
THRESHOLD_RULE = benchmark.THRESHOLD_RULE
LORA_CONFIG_METADATA = {
    "load_in_4bit": False,
    "base_dtype": "bfloat16 when supported, otherwise float16",
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "target_modules": "self-attention q_proj, k_proj, v_proj, o_proj only",
    "base_weights": "frozen",
}
STAGE1_CONFIG = {
    "predictive_input": "response only",
    "max_length": 256,
    "epochs": 3,
    "optimizer": "AdamW",
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "effective_train_batch_size": 16,
    "evaluation_batch_size": 8,
    "warmup_ratio": 0.10,
    "scheduler": "linear",
    "max_grad_norm": 1.0,
    "gradient_checkpointing": True,
    "loss": "BCEWithLogitsLoss_unweighted",
    "checkpoint_metric": "validation_macro_average_precision",
    "checkpoint_tie_break": "earliest_epoch",
    "external_logging": False,
}
LORA_TARGET_PATTERN = r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def no_vision_inputs(batch: dict[str, Any]) -> None:
    prohibited = {
        "pixel_values",
        "images",
        "aspect_ratio_ids",
        "aspect_ratio_mask",
        "cross_attention_mask",
    }
    require(not (prohibited & set(batch)), "vision input detected in text-only experiment")


def language_last_hidden(model: Any, batch: dict[str, Any]) -> Any:
    no_vision_inputs(batch)
    output = model(**batch, use_cache=False, return_dict=True)
    require(hasattr(output, "last_hidden_state"), "language model did not return last_hidden_state")
    return output.last_hidden_state


def validate_trainable_names(names: list[str]) -> None:
    require(names, "no trainable LoRA parameters")
    allowed_projection = re.compile(
        r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(lora_A|lora_B).*", re.I
    )
    for name in names:
        require("vision" not in name.lower(), f"vision parameter is trainable: {name}")
        require(
            allowed_projection.fullmatch(name) is not None,
            f"unexpected trainable parameter: {name}",
        )


def load_shared_bootstrap(
    test: pd.DataFrame, path: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    require(path.is_file(), f"shared transformer bootstrap plan missing: {path}")
    with np.load(path, allow_pickle=False) as plan:
        groups = plan["pseudonymous_student_groups"].astype(str)
        counts = plan["cluster_multiplicities"]
        seed = int(plan["seed"])
    clusters = benchmark.pseudonymous_students(test)
    require(seed == 42, "shared transformer bootstrap seed must be 42")
    require(counts.shape == (1000, len(groups)), "shared transformer bootstrap shape mismatch")
    require(
        sorted(clusters.unique()) == groups.tolist(),
        "Test student groups differ from shared bootstrap",
    )
    codes = pd.Categorical(clusters, categories=groups).codes
    require((codes >= 0).all(), "unmapped Test student group")
    return (
        codes,
        counts,
        {
            "path": str(path.resolve()),
            "sha256": benchmark.sha256(path),
            "seed": seed,
            "replicates": 1000,
            "student_clusters": len(groups),
        },
    )


def tokenize_frames(tokenizer: Any, frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    result = {}
    for split, frame in frames.items():
        encoded = tokenizer(
            frame.response.tolist(),
            truncation=True,
            max_length=STAGE1_CONFIG["max_length"],
            padding=False,
            add_special_tokens=True,
        )
        no_vision_inputs(dict(encoded))
        result[split] = encoded
    return result


def load_lora_language_model() -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, LlamaModel

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None:
        require(tokenizer.eos_token_id is not None, "tokenizer has neither pad nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    base = LlamaModel.from_pretrained(
        MODEL_ID,
        torch_dtype=compute_dtype,
        device_map={"": torch.cuda.current_device()},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    module_names = {name for name, _ in base.named_modules()}
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
        require(
            any(name.endswith(f"self_attn.{projection}") for name in module_names),
            f"cached Llama architecture lacks self-attention {projection}",
        )
    base.config.use_cache = False
    base.config.pad_token_id = tokenizer.pad_token_id
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_TARGET_PATTERN,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    model = get_peft_model(base, lora)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    validate_trainable_names(trainable)
    metadata = {
        "model_class": "LlamaModel",
        "causal_lm_head_loaded": False,
        "base_model_quantized": False,
        "base_weights_frozen": True,
        "tokenizer_class": tokenizer.__class__.__name__,
        "padding_token_rule": "EOS token used as pad token only when tokenizer has no pad token",
        "chat_template_applied": False,
        "compute_dtype": str(compute_dtype),
        "trainable_language_parameter_names": trainable,
    }
    return model, tokenizer, metadata


def predict_stage1(model: Any, classifier: Any, data_loader: Any, dtype: Any) -> np.ndarray:
    import torch

    model.eval()
    classifier.eval()
    chunks = []
    with torch.inference_mode():
        for batch in data_loader:
            batch.pop("labels", None)
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype):
                hidden = language_last_hidden(model, batch)
                pooled = benchmark.masked_mean_pool(hidden, batch["attention_mask"])
            chunks.append(torch.sigmoid(classifier(pooled.float())).cpu().numpy())
    return np.concatenate(chunks)


def task_adapt_lora(
    model: Any,
    tokenizer: Any,
    tokenized: dict[str, dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    seed: int,
    workers: int,
    seed_dir: Path,
) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import get_linear_schedule_with_warmup

    benchmark.reset_seeds(seed)
    y_train = frames["train"][LABELS].to_numpy(dtype=np.float32)
    y_validation = frames["validation"][LABELS].to_numpy(dtype=np.int8)
    train_loader = benchmark.loader(
        benchmark.EncodedDataset(tokenized["train"], y_train), tokenizer, 4, True, seed, workers
    )
    validation_loader = benchmark.loader(
        benchmark.EncodedDataset(tokenized["validation"], y_validation.astype(np.float32)),
        tokenizer,
        8,
        False,
        seed,
        workers,
    )
    hidden_size = int(model.base_model.model.config.hidden_size)
    classifier = torch.nn.Linear(hidden_size, 5, dtype=torch.float32, device="cuda")
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_parameters.extend(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable_parameters, lr=2e-4, weight_decay=0.01)
    updates_per_epoch = math.ceil(len(train_loader) / 4)
    total_updates = updates_per_epoch * 3
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total_updates * 0.10), total_updates
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    best_score, best_epoch, best_adapter, best_classifier, history = -np.inf, None, None, None, []
    for epoch in range(1, 4):
        model.train()
        classifier.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=dtype):
                hidden = language_last_hidden(model, batch)
                pooled = benchmark.masked_mean_pool(hidden, batch["attention_mask"])
                raw_loss = criterion(classifier(pooled.float()), labels)
                loss = raw_loss / 4
            scaler.scale(loss).backward()
            loss_total += float(raw_loss.detach())
            if step % 4 == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        probabilities = predict_stage1(model, classifier, validation_loader, dtype)
        score = float(average_precision_score(y_validation, probabilities, average="macro"))
        history.append(
            {
                "epoch": epoch,
                "train_mean_microbatch_loss": loss_total / len(train_loader),
                "validation_macro_average_precision": score,
            }
        )
        print(f"seed {seed} Stage 1 epoch {epoch}/3 validation macro AP={score:.8f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_adapter = {
                key: value.detach().cpu().clone()
                for key, value in get_peft_model_state_dict(model).items()
            }
            best_classifier = {
                key: value.detach().cpu().clone() for key, value in classifier.state_dict().items()
            }
    require(
        best_adapter is not None and best_classifier is not None, "Stage 1 produced no checkpoint"
    )
    set_peft_model_state_dict(model, best_adapter)
    classifier.load_state_dict(best_classifier)
    adapter_dir = seed_dir / "selected_lora_adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    torch.save(best_classifier, seed_dir / "stage1_classifier.pt")
    metadata = {
        "selected_epoch": best_epoch,
        "validation_macro_average_precision": best_score,
        "history": history,
        "adapter_directory": adapter_dir.name,
        "adapter_tree_sha256": benchmark.tree_sha256(adapter_dir),
        "temporary_classifier_sha256": benchmark.sha256(seed_dir / "stage1_classifier.pt"),
        "temporary_classifier_used_for_predictions": False,
    }
    del optimizer, scheduler, best_adapter, best_classifier
    gc.collect()
    torch.cuda.empty_cache()
    return model, classifier, metadata


def extract_embeddings(
    model: Any,
    tokenizer: Any,
    tokenized: dict[str, dict[str, Any]],
    seed: int,
    workers: int,
    seed_dir: Path,
) -> tuple[dict[str, np.ndarray], int]:
    import torch

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    matrices = {}
    hidden_size = int(model.base_model.model.config.hidden_size)
    for split, encoding in tokenized.items():
        dataset = benchmark.EncodedDataset(encoding)
        data_loader = benchmark.loader(dataset, tokenizer, 8, False, seed, workers)
        chunks = []
        with torch.inference_mode():
            for batch in data_loader:
                batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
                with torch.autocast(device_type="cuda", dtype=dtype):
                    hidden = language_last_hidden(model, batch)
                    pooled = benchmark.masked_mean_pool(hidden, batch["attention_mask"])
                chunks.append(pooled.float().cpu().numpy())
        matrix = np.concatenate(chunks).astype(np.float32, copy=False)
        require(
            matrix.shape == (len(dataset), hidden_size),
            f"invalid {split} embedding shape",
        )
        require(np.isfinite(matrix).all(), f"non-finite {split} embeddings")
        np.save(seed_dir / f"{split}_embeddings.npy", matrix)
        matrices[split] = matrix
        print(f"seed {seed} Stage 2 {split}: saved {matrix.shape} text-only vectors", flush=True)
    return matrices, hidden_size


def save_split_artifacts(
    seed_dir: Path, frames: dict[str, pd.DataFrame], audit: dict[str, Any]
) -> None:
    for split, frame in frames.items():
        np.save(seed_dir / f"{split}_labels.npy", frame[LABELS].to_numpy(dtype=np.int8))
        mapping = pd.DataFrame(
            {
                "source_index": frame.source_index,
                "student_cluster_id": benchmark.pseudonymous_students(frame),
                "split": split,
            }
        )
        benchmark.write_csv(seed_dir / f"{split}_source_mapping.csv", mapping)
    benchmark.write_json(
        seed_dir / "representation_manifest.json",
        {
            "model": MODEL_NAME,
            "model_id": MODEL_ID,
            "labels_in_order": LABELS,
            "pooling_rule": POOLING_RULE,
            "language_pathway_only": True,
            "vision_inputs_or_features_used": False,
            "split_sha256": audit["sha256"],
            "contains_raw_response_text": False,
        },
    )


def seed_is_complete(output_dir: Path, seed: int, condition: str) -> bool:
    seed_dir = output_dir / f"seed_{seed}"
    marker = seed_dir / "SEED_COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
        return (
            value.get("status") == "complete"
            and value.get("model") == MODEL_NAME
            and value.get("condition") == condition
            and value.get("seed") == seed
            and all((seed_dir / relative).exists() for relative in value.get("required_files", []))
        )
    except (OSError, json.JSONDecodeError):
        return False


def prepare_seed(output_dir: Path, seed: int, condition: str) -> tuple[Path, bool]:
    seed_dir = output_dir / f"seed_{seed}"
    if seed_is_complete(output_dir, seed, condition):
        print(f"{MODEL_DISPLAY} {condition} seed {seed} already complete — skipping", flush=True)
        return seed_dir, True
    if seed_dir.exists():
        print(f"{MODEL_DISPLAY} {condition} seed {seed} incomplete — restarting", flush=True)
        shutil.rmtree(seed_dir)
    else:
        print(f"{MODEL_DISPLAY} {condition} seed {seed} not started — starting", flush=True)
    seed_dir.mkdir(parents=True)
    (seed_dir / "predictions").mkdir()
    return seed_dir, False


def bootstrap_and_metrics(
    engine: Any,
    codes: np.ndarray,
    counts: np.ndarray,
    seed: int,
    seed_dir: Path,
    condition: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    aggregate, labels = benchmark.metric_rows(engine, MODEL_NAME, seed)
    bootstrap_rows = benchmark.bootstrap_rows(engine, codes, counts, MODEL_NAME, seed, seed_dir)
    for row in aggregate + labels + bootstrap_rows:
        row["condition"] = condition
    return aggregate, labels, bootstrap_rows


def run_augmented_seed(args: argparse.Namespace) -> None:
    import torch

    require(torch.cuda.is_available(), "CUDA is required; refusing CPU training")
    seed_dir, complete = prepare_seed(args.output_dir, args.seed, CONDITION)
    if complete:
        finalize_augmented(args.output_dir)
        return
    started = time.perf_counter()
    benchmark.reset_seeds(args.seed)
    paths = {split: getattr(args, split).resolve() for split in ("train", "validation", "test")}
    frames, audit = benchmark.audit_inputs(paths)
    codes, counts, bootstrap_metadata = load_shared_bootstrap(
        frames["test"], args.bootstrap_plan.resolve()
    )
    save_split_artifacts(seed_dir, frames, audit)
    model, tokenizer, loading_metadata = load_lora_language_model()
    tokenized = tokenize_frames(tokenizer, frames)
    stage1_start = time.perf_counter()
    model, temporary_classifier, stage1_metadata = task_adapt_lora(
        model, tokenizer, tokenized, frames, args.seed, args.workers, seed_dir
    )
    stage1_seconds = time.perf_counter() - stage1_start
    del temporary_classifier
    stage2_start = time.perf_counter()
    embeddings, hidden_size = extract_embeddings(
        model, tokenizer, tokenized, args.seed, args.workers, seed_dir
    )
    stage2_seconds = time.perf_counter() - stage2_start
    del model, tokenizer, tokenized
    gc.collect()
    torch.cuda.empty_cache()
    y = {split: frame[LABELS].to_numpy(dtype=np.int8) for split, frame in frames.items()}
    stage3_start = time.perf_counter()
    head, head_metadata = benchmark.train_linear_head(embeddings, y, args.seed, seed_dir)
    validation_probabilities = benchmark.head_probabilities(head, embeddings["validation"])
    thresholds = benchmark.select_thresholds(y["validation"], validation_probabilities)
    test_probabilities = benchmark.head_probabilities(head, embeddings["test"])
    stage3_seconds = time.perf_counter() - stage3_start
    benchmark.save_predictions(
        seed_dir / "predictions" / "validation.csv",
        frames["validation"],
        validation_probabilities,
        thresholds,
        MODEL_NAME,
        args.seed,
        "validation",
    )
    benchmark.save_predictions(
        seed_dir / "predictions" / "test.csv",
        frames["test"],
        test_probabilities,
        thresholds,
        MODEL_NAME,
        args.seed,
        "test",
    )
    engine = benchmark.MetricEngine(y["test"], test_probabilities, thresholds)
    aggregate, labels, bootstrap_rows = bootstrap_and_metrics(
        engine, codes, counts, args.seed, seed_dir, CONDITION
    )
    benchmark.write_csv(seed_dir / "run_metrics.csv", pd.DataFrame(aggregate))
    benchmark.write_csv(seed_dir / "label_metrics.csv", pd.DataFrame(labels))
    benchmark.write_csv(seed_dir / "bootstrap_ci.csv", pd.DataFrame(bootstrap_rows))
    threshold_rows = [
        {
            "condition": CONDITION,
            "model": MODEL_NAME,
            "run_id": f"seed_{args.seed}",
            "seed": args.seed,
            "label": label,
            "threshold": thresholds[index],
            "selection_split": "validation",
            "selection_rule": THRESHOLD_RULE,
        }
        for index, label in enumerate(LABELS)
    ]
    benchmark.write_csv(seed_dir / "thresholds.csv", pd.DataFrame(threshold_rows))
    runtime = {
        "condition": CONDITION,
        "model": MODEL_NAME,
        "run_id": f"seed_{args.seed}",
        "seed": args.seed,
        "stage1_seconds": stage1_seconds,
        "stage2_seconds": stage2_seconds,
        "stage3_seconds": stage3_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    benchmark.write_json(seed_dir / "runtime.json", runtime)
    manifest = {
        "condition": CONDITION,
        "model": MODEL_NAME,
        "model_id": MODEL_ID,
        "seed": args.seed,
        "loading": loading_metadata,
        "lora": LORA_CONFIG_METADATA,
        "stage1_config": STAGE1_CONFIG,
        "stage1_checkpoint": stage1_metadata,
        "hidden_dimension": hidden_size,
        "pooling_rule": POOLING_RULE,
        "stage3_head_config": HEAD_CONFIG,
        "stage3_head": head_metadata,
        "thresholds": dict(zip(LABELS, thresholds.tolist())),
        "threshold_rule": THRESHOLD_RULE,
        "bootstrap": bootstrap_metadata,
        "split_sha256": audit["sha256"],
        "test_used_for_selection": False,
        "vision_inputs_or_features_used": False,
    }
    benchmark.write_json(seed_dir / "seed_manifest.json", manifest)
    required = [
        "selected_lora_adapter",
        "stage1_classifier.pt",
        "train_embeddings.npy",
        "validation_embeddings.npy",
        "test_embeddings.npy",
        "train_labels.npy",
        "validation_labels.npy",
        "test_labels.npy",
        "train_source_mapping.csv",
        "validation_source_mapping.csv",
        "test_source_mapping.csv",
        "representation_manifest.json",
        f"{CONDITION}_linear_head.pt",
        "thresholds.csv",
        "run_metrics.csv",
        "label_metrics.csv",
        "bootstrap_ci.csv",
        "bootstrap_samples.npy",
        "bootstrap_metric_keys.json",
        "runtime.json",
        "seed_manifest.json",
        "predictions/validation.csv",
        "predictions/test.csv",
    ]
    benchmark.write_json(
        seed_dir / "SEED_COMPLETE.json",
        {
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "condition": CONDITION,
            "model": MODEL_NAME,
            "seed": args.seed,
            "required_files": required,
        },
    )
    del head, embeddings
    torch.cuda.empty_cache()
    print(f"{MODEL_DISPLAY} {CONDITION} seed {args.seed} complete", flush=True)
    finalize_augmented(args.output_dir)


def acquire_finalize_lock(output_dir: Path) -> Path | None:
    lock = output_dir / "artifacts" / "finalize.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
        (lock / "owner.json").write_text(
            json.dumps({"pid": os.getpid(), "created": time.time()}), encoding="utf-8"
        )
        return lock
    except FileExistsError:
        try:
            age = time.time() - lock.stat().st_mtime
            if age > 24 * 60 * 60:
                shutil.rmtree(lock)
                lock.mkdir()
                return lock
        except FileNotFoundError:
            return acquire_finalize_lock(output_dir)
        return None


def release_finalize_lock(lock: Path) -> None:
    shutil.rmtree(lock, ignore_errors=True)


def all_seed_markers_complete(output_dir: Path, condition: str) -> bool:
    return all(seed_is_complete(output_dir, seed, condition) for seed in SEEDS)


def summary_frame(run: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    values = pd.concat(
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
    return (
        values.groupby(
            ["condition", "model", "split", "scope", "label", "metric", "averaging"], dropna=False
        )["value"]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )


def mean_bootstrap_rows(
    seed_dirs: list[Path], summary: pd.DataFrame, condition: str
) -> list[dict[str, Any]]:
    samples = [np.load(path / "bootstrap_samples.npy", allow_pickle=False) for path in seed_dirs]
    mean_samples = np.mean(np.stack(samples), axis=0)
    keys = [
        tuple(item)
        for item in json.loads((seed_dirs[0] / "bootstrap_metric_keys.json").read_text())
    ]
    point_map = {
        (row.scope, row.label, row.metric, row.averaging): row["mean"]
        for _, row in summary.iterrows()
    }
    rows = []
    for index, key in enumerate(keys):
        valid = mean_samples[:, index][np.isfinite(mean_samples[:, index])]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        rows.append(
            {
                "condition": condition,
                "model": MODEL_NAME,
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
    return rows


def finalize_augmented(output_dir: Path) -> None:
    if not all_seed_markers_complete(output_dir, CONDITION):
        print(f"{CONDITION.capitalize()} finalization waiting for all five seed markers", flush=True)
        return
    overall = output_dir / f"LLAMA32_3B_{CONDITION.upper()}_COMPLETE.json"
    if overall.is_file():
        print(f"Llama {CONDITION} aggregate outputs already complete", flush=True)
        return
    lock = acquire_finalize_lock(output_dir)
    if lock is None:
        print(f"Another task owns the {CONDITION} finalization lock", flush=True)
        return
    try:
        if overall.is_file():
            return
        seed_dirs = [output_dir / f"seed_{seed}" for seed in SEEDS]
        results = output_dir / "results"
        results.mkdir(parents=True, exist_ok=True)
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
        summary = summary_frame(run, labels)
        mean_ci = mean_bootstrap_rows(seed_dirs, summary, CONDITION)
        benchmark.write_csv(results / "llama32_3b_run_metrics.csv", run)
        benchmark.write_csv(results / "llama32_3b_label_metrics.csv", labels)
        benchmark.write_csv(results / "llama32_3b_summary_metrics.csv", summary)
        benchmark.write_csv(results / "llama32_3b_thresholds.csv", thresholds)
        benchmark.write_csv(
            results / "llama32_3b_bootstrap_ci.csv",
            pd.concat([cis, pd.DataFrame(mean_ci)], ignore_index=True),
        )
        runtimes = pd.DataFrame(
            [json.loads((path / "runtime.json").read_text()) for path in seed_dirs]
        )
        manifests = [json.loads((path / "seed_manifest.json").read_text()) for path in seed_dirs]
        benchmark.write_csv(results / "llama32_3b_runtime.csv", runtimes)
        benchmark.write_json(
            results / "llama32_3b_model_configs.json",
            {
                "protocol_version": f"llama32_3b_bf16_lora_three_stage_{CONDITION}",
                "condition": CONDITION,
                "model": MODEL_NAME,
                "model_id": MODEL_ID,
                "seeds": SEEDS,
                "lora": LORA_CONFIG_METADATA,
                "stage1": STAGE1_CONFIG,
                "representation": {"pooling_rule": POOLING_RULE},
                "stage3_head": HEAD_CONFIG,
                "threshold_selection": THRESHOLD_RULE,
                "seed_manifests": manifests,
            },
        )
        benchmark.write_json(
            results / "llama32_3b_validation_checks.json",
            {
                "status": "passed",
                "condition": CONDITION,
                "augmentation_performed": True,
                "seed_markers": SEEDS,
                "response_only": True,
                "text_only_pretrained_checkpoint": True,
                "generation_or_lm_logits_used": False,
                "shared_bootstrap_exact_reuse": True,
                "test_used_for_selection": False,
            },
        )
        benchmark.write_json(
            overall,
            {
                "status": "complete",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "condition": CONDITION,
                "model": MODEL_NAME,
                "model_id": MODEL_ID,
                "seeds": SEEDS,
            },
        )
        print(f"Llama {CONDITION} aggregate finalization complete", flush=True)
    finally:
        release_finalize_lock(lock)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Llama 3.2 3B classifier with LoRA.")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-plan", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    for name in ("train", "validation", "test", "output_dir", "bootstrap_plan", "seed"):
        require(getattr(args, name) is not None, f"--{name.replace('_', '-')} is required")
    require(args.seed in SEEDS, "seed must be one of 42, 43, 44, 45, 46")
    require(0 <= args.workers <= 8, "workers must be 0-8")
    args.output_dir = args.output_dir.resolve()
    require(
        not args.output_dir.is_relative_to(Path(__file__).resolve().parents[1]),
        "Set the output directory outside the source tree.",
    )
    paths = {split: getattr(args, split).resolve() for split in ("train", "validation", "test")}
    frames, _ = benchmark.audit_inputs(paths)
    load_shared_bootstrap(frames["test"], args.bootstrap_plan.resolve())
    for child in ("results", "predictions", "artifacts", "logs"):
        (args.output_dir / child).mkdir(parents=True, exist_ok=True)
    run_augmented_seed(args)


if __name__ == "__main__":
    main()
