from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlsmote import model_directory

MODEL_DIR = model_directory()
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from llama32_3b import (
    HEAD_CONFIG,
    LABELS,
    MODEL_DISPLAY,
    MODEL_ID,
    MODEL_NAME,
    POOLING_RULE,
    SEEDS,
    THRESHOLD_RULE,
    acquire_finalize_lock,
    all_seed_markers_complete,
    benchmark,
    bootstrap_and_metrics,
    mean_bootstrap_rows,
    prepare_seed,
    release_finalize_lock,
    require,
    seed_is_complete,
    summary_frame,
)


def transformer_smote_module() -> Any:
    import common_transformer_smote

    return common_transformer_smote


def llama_original_paths(original_output: Path, seed: int) -> list[Path]:
    seed_dir = original_output / f"seed_{seed}"
    paths = [
        seed_dir / "SEED_COMPLETE.json",
        seed_dir / "seed_manifest.json",
        seed_dir / "representation_manifest.json",
        seed_dir / "bootstrap_samples.npy",
        seed_dir / "bootstrap_metric_keys.json",
        seed_dir / "run_metrics.csv",
        seed_dir / "predictions" / "validation.csv",
        seed_dir / "predictions" / "test.csv",
    ]
    for split in ("train", "validation", "test"):
        paths.extend(
            [
                seed_dir / f"{split}_embeddings.npy",
                seed_dir / f"{split}_labels.npy",
                seed_dir / f"{split}_source_mapping.csv",
            ]
        )
    return paths


def file_state(paths: list[Path]) -> dict[str, tuple[int, int]]:
    return {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}


def validate_llama_original_seed(original_output: Path, seed: int) -> dict[str, Any]:
    smote = transformer_smote_module()
    require(
        seed_is_complete(original_output, seed, "original"),
        f"Llama Original seed {seed} is incomplete",
    )
    paths = llama_original_paths(original_output, seed)
    for path in paths:
        require(path.exists(), f"missing Llama Original artifact: {path}")
    seed_dir = original_output / f"seed_{seed}"
    manifest = json.loads((seed_dir / "seed_manifest.json").read_text(encoding="utf-8"))
    representation = json.loads(
        (seed_dir / "representation_manifest.json").read_text(encoding="utf-8")
    )
    require(
        manifest.get("model") == MODEL_NAME and manifest.get("model_id") == MODEL_ID,
        "Original model mismatch",
    )
    require(manifest.get("seed") == seed, "Original seed mismatch")
    require(
        smote.normalized_json(manifest.get("stage3_head_config"))
        == smote.normalized_json(HEAD_CONFIG),
        "Original/SMOTE head configuration mismatch",
    )
    require(representation.get("labels_in_order") == LABELS, "Original label order mismatch")
    require(representation.get("pooling_rule") == POOLING_RULE, "Original pooling rule mismatch")
    require(
        representation.get("language_pathway_only") is True, "Original is not marked language-only"
    )
    require(
        representation.get("vision_inputs_or_features_used") is False,
        "Original manifest indicates vision use",
    )
    loading = manifest.get("loading", {})
    require(
        loading.get("model_class") == "LlamaModel",
        "Original did not use the Llama decoder backbone",
    )
    require(
        loading.get("base_model_quantized") is False,
        "Original unexpectedly quantized the base model",
    )
    require(loading.get("causal_lm_head_loaded") is False, "Original loaded the causal-LM head")
    require(loading.get("chat_template_applied") is False, "Original used chat formatting")
    embeddings: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    mappings: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    dimension = None
    for split, expected in benchmark.EXPECTED_ROWS.items():
        embedding_path = seed_dir / f"{split}_embeddings.npy"
        label_path = seed_dir / f"{split}_labels.npy"
        mapping_path = seed_dir / f"{split}_source_mapping.csv"
        embeddings[split] = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
        labels[split] = np.load(label_path, allow_pickle=False)
        mappings[split] = pd.read_csv(mapping_path, dtype=str, keep_default_na=False)
        require(
            embeddings[split].shape[0] == expected and embeddings[split].ndim == 2,
            f"{split} embedding shape mismatch",
        )
        require(
            embeddings[split].dtype == np.float32 and smote.finite_in_chunks(embeddings[split]),
            f"invalid {split} embeddings",
        )
        dimension = embeddings[split].shape[1] if dimension is None else dimension
        require(embeddings[split].shape[1] == dimension, "embedding dimensions differ")
        require(
            labels[split].shape == (expected, 5) and np.isin(labels[split], [0, 1]).all(),
            f"invalid {split} labels",
        )
        require(len(mappings[split]) == expected, f"{split} mapping row mismatch")
        require(
            {"source_index", "student_cluster_id", "split"}.issubset(mappings[split].columns),
            f"invalid {split} mapping",
        )
        require(
            mappings[split].source_index.is_unique
            and mappings[split].source_index.str.strip().ne("").all(),
            f"invalid {split} source IDs",
        )
        require(
            mappings[split].student_cluster_id.str.strip().ne("").all(),
            f"invalid {split} student groups",
        )
        require(mappings[split].split.eq(split).all(), f"{split} mapping split mismatch")
        hashes[embedding_path.name] = benchmark.sha256(embedding_path)
        hashes[label_path.name] = benchmark.sha256(label_path)
        hashes[mapping_path.name] = benchmark.sha256(mapping_path)
        if split in ("validation", "test"):
            prediction = pd.read_csv(
                seed_dir / "predictions" / f"{split}.csv", dtype=str, keep_default_na=False
            )
            require(
                prediction.source_index.tolist() == mappings[split].source_index.tolist(),
                f"{split} prediction/source mapping mismatch",
            )
            require(
                prediction.student_cluster_id.tolist()
                == mappings[split].student_cluster_id.tolist(),
                f"{split} prediction/student grouping mismatch",
            )
            for index, label in enumerate(LABELS):
                require(
                    np.array_equal(
                        prediction[f"true_{label}"].astype(np.int8), labels[split][:, index]
                    ),
                    f"{split} prediction/label mismatch for {label}",
                )
    require(
        int(dimension) == int(manifest.get("hidden_dimension")),
        "manifest hidden dimension mismatch",
    )
    checkpoint_hash = manifest.get("stage1_checkpoint", {}).get("adapter_tree_sha256")
    require(
        isinstance(checkpoint_hash, str) and len(checkpoint_hash) == 64,
        "missing selected adapter hash",
    )
    return {
        "seed_dir": seed_dir,
        "embeddings": embeddings,
        "labels": labels,
        "mappings": mappings,
        "dimension": int(dimension),
        "manifest": manifest,
        "representation": representation,
        "artifact_hashes": hashes,
        "protected_state": file_state(paths),
        "checkpoint_hash": checkpoint_hash,
    }


def validate_llama_original(original_output: Path) -> None:
    marker = original_output / "LLAMA32_3B_ORIGINAL_COMPLETE.json"
    require(marker.is_file(), f"missing completed Llama Original marker: {marker}")
    value = json.loads(marker.read_text(encoding="utf-8"))
    require(
        value.get("status") == "complete" and value.get("model") == MODEL_NAME,
        "invalid Original marker",
    )
    reference_labels = reference_sources = None
    for seed in SEEDS:
        require(
            seed_is_complete(original_output, seed, "original"),
            f"Llama Original seed {seed} is incomplete",
        )
        for path in llama_original_paths(original_output, seed):
            require(path.exists(), f"missing Llama Original artifact: {path}")
        seed_dir = original_output / f"seed_{seed}"
        current_labels = np.load(seed_dir / "train_labels.npy", allow_pickle=False)
        current_sources = pd.read_csv(
            seed_dir / "train_source_mapping.csv", dtype=str, keep_default_na=False
        ).source_index.to_numpy()
        if reference_labels is None:
            reference_labels, reference_sources = current_labels.copy(), current_sources.copy()
        else:
            require(
                np.array_equal(current_labels, reference_labels),
                "Train labels differ across Original seeds",
            )
            require(
                np.array_equal(current_sources, reference_sources),
                "Train row order differs across Original seeds",
            )


def validate_llama_bootstrap(
    path: Path, artifacts: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    require(path.is_file(), f"shared transformer bootstrap plan missing: {path}")
    with np.load(path, allow_pickle=False) as plan:
        groups = plan["pseudonymous_student_groups"].astype(str)
        counts = plan["cluster_multiplicities"]
        bootstrap_seed = int(plan["seed"])
    require(
        bootstrap_seed == 42 and counts.shape == (1000, len(groups)),
        "invalid shared bootstrap plan",
    )
    mapping = artifacts["mappings"]["test"]
    require(
        sorted(mapping.student_cluster_id.unique()) == groups.tolist(),
        "Test groups differ from bootstrap plan",
    )
    codes = pd.Categorical(mapping.student_cluster_id, categories=groups).codes
    require((codes >= 0).all(), "unmapped Test group")
    prediction = pd.read_csv(artifacts["seed_dir"] / "predictions" / "test.csv")
    y_true = prediction[[f"true_{label}" for label in LABELS]].to_numpy(dtype=np.int8)
    probabilities = prediction[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    thresholds = (
        prediction[[f"threshold_{label}" for label in LABELS]].iloc[0].to_numpy(dtype=float)
    )
    engine = benchmark.MetricEngine(y_true, probabilities, thresholds)
    saved = np.load(
        artifacts["seed_dir"] / "bootstrap_samples.npy", mmap_mode="r", allow_pickle=False
    )
    keys = [
        tuple(item)
        for item in json.loads((artifacts["seed_dir"] / "bootstrap_metric_keys.json").read_text())
    ]
    require(saved.shape == (1000, len(keys)), "Original bootstrap sample shape mismatch")
    for replicate in (0, 499, 999):
        values = engine.evaluate(counts[replicate][codes])
        expected = np.asarray([values[key] for key in keys])
        require(
            np.allclose(saved[replicate], expected, rtol=0, atol=1e-12, equal_nan=True),
            "shared plan does not reproduce Original bootstrap samples",
        )
    return (
        codes,
        counts,
        {
            "path": str(path.resolve()),
            "sha256": benchmark.sha256(path),
            "seed": 42,
            "replicates": 1000,
            "student_clusters": len(groups),
            "original_check_draws": [0, 499, 999],
            "original_check_draws_match": True,
        },
    )


def save_smote_predictions(
    path: Path,
    mapping: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
    seed: int,
    split: str,
) -> None:
    output = pd.DataFrame(
        {
            "source_index": mapping.source_index,
            "student_cluster_id": mapping.student_cluster_id,
            "condition": "smote",
            "model": MODEL_NAME,
            "run_id": f"seed_{seed}",
            "seed": seed,
            "split": split,
        }
    )
    for index, label in enumerate(LABELS):
        output[f"true_{label}"] = labels[:, index]
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"pred_{label}"] = (probabilities[:, index] >= thresholds[index]).astype(np.int8)
        output[f"threshold_{label}"] = thresholds[index]
    benchmark.write_csv(path, output)


def run_smote_seed(args: argparse.Namespace) -> None:
    import torch

    require(
        torch.cuda.is_available(),
        "CUDA is required for linear-head training; refusing CPU training",
    )
    seed_dir, complete = prepare_seed(args.output_dir, args.seed, "smote")
    if complete:
        finalize_smote(args.original_output, args.output_dir, args.bootstrap_plan)
        return
    started = time.perf_counter()
    artifacts = validate_llama_original_seed(args.original_output, args.seed)
    codes, counts, bootstrap_metadata = validate_llama_bootstrap(args.bootstrap_plan, artifacts)
    smote = transformer_smote_module()
    resampling_start = time.perf_counter()
    resampled = smote.dense_mlsmote(
        artifacts["embeddings"]["train"],
        artifacts["labels"]["train"],
        seed=args.seed,
        jobs=args.jobs,
    )
    resampling_seconds = time.perf_counter() - resampling_start
    require(
        resampled.summary["initial_minority_labels"] == ["affective_support", "direct_guidance"],
        "initial minority labels differ from the frozen expectation",
    )
    require(
        resampled.summary["passes"] == smote.RESAMPLING_PASSES
        and resampled.summary["synthetic_rows"] > 0
        and resampled.summary["synthetic_rows"]
        == resampled.summary["resampled_train_rows"] - resampled.summary["original_train_rows"],
        "synthetic-row summary check failed",
    )
    np.save(seed_dir / "synthetic_train_embeddings.npy", resampled.x_synthetic)
    np.save(seed_dir / "synthetic_train_labels.npy", resampled.y_synthetic)
    benchmark.write_csv(seed_dir / "synthetic_provenance.csv", resampled.provenance)
    benchmark.write_csv(seed_dir / "label_imbalance.csv", resampled.imbalance)
    benchmark.write_json(seed_dir / "resampling_summary.json", resampled.summary)
    head_start = time.perf_counter()
    head, head_metadata = benchmark.train_linear_head(
        {
            "train": resampled.x_resampled,
            "validation": np.asarray(artifacts["embeddings"]["validation"]),
        },
        {"train": resampled.y_resampled, "validation": artifacts["labels"]["validation"]},
        args.seed,
        seed_dir,
    )
    original_head = seed_dir / "original_linear_head.pt"
    smote_head = seed_dir / "smote_linear_head.pt"
    original_head.replace(smote_head)
    head_metadata.update(
        {"checkpoint": smote_head.name, "checkpoint_sha256": benchmark.sha256(smote_head)}
    )
    validation_probabilities = benchmark.head_probabilities(
        head, np.asarray(artifacts["embeddings"]["validation"])
    )
    thresholds = benchmark.select_thresholds(
        artifacts["labels"]["validation"], validation_probabilities
    )
    test_probabilities = benchmark.head_probabilities(
        head, np.asarray(artifacts["embeddings"]["test"])
    )
    head_seconds = time.perf_counter() - head_start
    save_smote_predictions(
        seed_dir / "predictions" / "validation.csv",
        artifacts["mappings"]["validation"],
        artifacts["labels"]["validation"],
        validation_probabilities,
        thresholds,
        args.seed,
        "validation",
    )
    save_smote_predictions(
        seed_dir / "predictions" / "test.csv",
        artifacts["mappings"]["test"],
        artifacts["labels"]["test"],
        test_probabilities,
        thresholds,
        args.seed,
        "test",
    )
    engine = benchmark.MetricEngine(artifacts["labels"]["test"], test_probabilities, thresholds)
    aggregate, per_label, bootstrap_rows = bootstrap_and_metrics(
        engine, codes, counts, args.seed, seed_dir, "smote"
    )
    benchmark.write_csv(seed_dir / "run_metrics.csv", pd.DataFrame(aggregate))
    benchmark.write_csv(seed_dir / "label_metrics.csv", pd.DataFrame(per_label))
    benchmark.write_csv(seed_dir / "bootstrap_ci.csv", pd.DataFrame(bootstrap_rows))
    benchmark.write_csv(
        seed_dir / "thresholds.csv",
        pd.DataFrame(
            [
                {
                    "condition": "smote",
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
        ),
    )
    benchmark.write_json(
        seed_dir / "runtime.json",
        {
            "condition": "smote",
            "model": MODEL_NAME,
            "run_id": f"seed_{args.seed}",
            "seed": args.seed,
            "artifact_validation_seconds": resampling_start - started,
            "mlsmote_seconds": resampling_seconds,
            "linear_head_and_evaluation_seconds": head_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    )
    require(
        file_state(llama_original_paths(args.original_output, args.seed))
        == artifacts["protected_state"],
        "a frozen Llama Original artifact changed during SMOTE",
    )
    benchmark.write_json(
        seed_dir / "seed_manifest.json",
        {
            "condition": "smote",
            "model": MODEL_NAME,
            "model_id": MODEL_ID,
            "seed": args.seed,
            "original_embeddings_reused_without_recomputation": True,
            "original_artifact_hashes": artifacts["artifact_hashes"],
            "original_adapter_checkpoint_hash": artifacts["checkpoint_hash"],
            "embedding_dimension": artifacts["dimension"],
            "pooling_rule": POOLING_RULE,
            "resampling": resampled.summary,
            "head_config": HEAD_CONFIG,
            "linear_head": head_metadata,
            "thresholds": dict(zip(LABELS, thresholds.tolist())),
            "threshold_rule": THRESHOLD_RULE,
            "bootstrap": bootstrap_metadata,
            "validation_test_embeddings_resampled": False,
            "llama_or_peft_loaded": False,
        },
    )
    required = [
        "synthetic_train_embeddings.npy",
        "synthetic_train_labels.npy",
        "synthetic_provenance.csv",
        "label_imbalance.csv",
        "resampling_summary.json",
        "smote_linear_head.pt",
        "run_metrics.csv",
        "label_metrics.csv",
        "thresholds.csv",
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
            "condition": "smote",
            "model": MODEL_NAME,
            "seed": args.seed,
            "required_files": required,
        },
    )
    del head, resampled
    torch.cuda.empty_cache()
    print(f"{MODEL_DISPLAY} SMOTE seed {args.seed} complete", flush=True)
    finalize_smote(args.original_output, args.output_dir, args.bootstrap_plan)


def paired_smote_rows(
    original_output: Path, seed_dirs: list[Path], run: pd.DataFrame
) -> pd.DataFrame:
    smote = transformer_smote_module()
    keys = [
        tuple(item)
        for item in json.loads((seed_dirs[0] / "bootstrap_metric_keys.json").read_text())
    ]
    rows, differences, points = (
        [],
        {key: [] for key in smote.PAIRED_METRICS},
        {key: [] for key in smote.PAIRED_METRICS},
    )
    for seed, seed_dir in zip(SEEDS, seed_dirs):
        smote_samples = np.load(seed_dir / "bootstrap_samples.npy", allow_pickle=False)
        original_seed = original_output / f"seed_{seed}"
        original_samples = np.load(original_seed / "bootstrap_samples.npy", allow_pickle=False)
        original_keys = [
            tuple(item)
            for item in json.loads((original_seed / "bootstrap_metric_keys.json").read_text())
        ]
        require(
            keys == original_keys and smote_samples.shape == original_samples.shape,
            "paired bootstrap mismatch",
        )
        smote_points = {
            (row.metric, row.averaging): row.value for row in run[run.seed == seed].itertuples()
        }
        original_run = pd.read_csv(original_seed / "run_metrics.csv")
        original_points = {
            (row.metric, row.averaging): row.value for row in original_run.itertuples()
        }
        for metric_key in smote.PAIRED_METRICS:
            column = keys.index(("aggregate", "all", *metric_key))
            draw_difference = smote_samples[:, column] - original_samples[:, column]
            valid = draw_difference[np.isfinite(draw_difference)]
            lower, upper = np.quantile(valid, [0.025, 0.975])
            smote_point, original_point = float(smote_points[metric_key]), float(
                original_points[metric_key]
            )
            rows.append(
                paired_row(
                    seed,
                    metric_key,
                    original_point,
                    smote_point,
                    lower,
                    upper,
                    len(draw_difference),
                )
            )
            differences[metric_key].append(draw_difference)
            points[metric_key].append((original_point, smote_point))
    for metric_key in smote.PAIRED_METRICS:
        draw_difference = np.mean(np.stack(differences[metric_key]), axis=0)
        valid = draw_difference[np.isfinite(draw_difference)]
        lower, upper = np.quantile(valid, [0.025, 0.975])
        original_point = float(np.mean([item[0] for item in points[metric_key]]))
        smote_point = float(np.mean([item[1] for item in points[metric_key]]))
        rows.append(
            paired_row(
                None, metric_key, original_point, smote_point, lower, upper, len(draw_difference)
            )
        )
    return pd.DataFrame(rows)


def paired_row(
    seed: int | None,
    metric_key: tuple[str, str],
    original_point: float,
    smote_point: float,
    lower: float,
    upper: float,
    replicates: int,
) -> dict[str, Any]:
    includes_zero = bool(lower <= 0 <= upper)
    return {
        "model": MODEL_NAME,
        "run_id": "mean_of_runs" if seed is None else f"seed_{seed}",
        "seed": np.nan if seed is None else seed,
        "metric": metric_key[0],
        "averaging": metric_key[1],
        "original_estimate": original_point,
        "smote_estimate": smote_point,
        "difference_smote_minus_original": smote_point - original_point,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": 0.95,
        "paired_bootstrap_replicates": replicates,
        "direction": "negative is favorable"
        if metric_key[0] == "hamming_loss"
        else "positive is favorable",
        "ci_includes_zero": includes_zero,
        "interpretation": "not clearly separated from zero"
        if includes_zero
        else "CI excludes zero",
    }


def finalize_smote(original_output: Path, output_dir: Path, bootstrap_path: Path) -> None:
    if not all_seed_markers_complete(output_dir, "smote"):
        print("SMOTE finalization waiting for all five seed markers", flush=True)
        return
    overall = output_dir / "LLAMA32_3B_SMOTE_COMPLETE.json"
    if overall.is_file():
        print("Llama SMOTE aggregate outputs already complete", flush=True)
        return
    lock = acquire_finalize_lock(output_dir)
    if lock is None:
        print("Another task owns the SMOTE finalization lock", flush=True)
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
        mean_ci = mean_bootstrap_rows(seed_dirs, summary, "smote")
        paired = paired_smote_rows(original_output, seed_dirs, run)
        benchmark.write_csv(results / "llama32_3b_smote_run_metrics.csv", run)
        benchmark.write_csv(results / "llama32_3b_smote_label_metrics.csv", labels)
        benchmark.write_csv(results / "llama32_3b_smote_summary_metrics.csv", summary)
        benchmark.write_csv(results / "llama32_3b_smote_thresholds.csv", thresholds)
        benchmark.write_csv(
            results / "llama32_3b_smote_bootstrap_ci.csv",
            pd.concat([cis, pd.DataFrame(mean_ci)], ignore_index=True),
        )
        benchmark.write_csv(results / "llama32_3b_smote_paired_vs_original.csv", paired)
        resampling, imbalance, runtimes, manifests = [], [], [], []
        for seed, path in zip(SEEDS, seed_dirs):
            item = json.loads((path / "resampling_summary.json").read_text())
            item.update({"condition": "smote", "model": MODEL_NAME, "run_id": f"seed_{seed}"})
            resampling.append(item)
            imbalance.append(
                pd.read_csv(path / "label_imbalance.csv").assign(
                    condition="smote", model=MODEL_NAME
                )
            )
            runtimes.append(json.loads((path / "runtime.json").read_text()))
            manifests.append(json.loads((path / "seed_manifest.json").read_text()))
        benchmark.write_csv(
            results / "llama32_3b_smote_resampling_summary.csv", pd.DataFrame(resampling)
        )
        benchmark.write_csv(
            results / "llama32_3b_smote_label_imbalance.csv",
            pd.concat(imbalance, ignore_index=True),
        )
        benchmark.write_csv(results / "llama32_3b_smote_runtime.csv", pd.DataFrame(runtimes))
        benchmark.write_json(
            results / "llama32_3b_smote_model_configs.json",
            {
                "protocol_version": "llama32_3b_frozen_contextual_embedding_mlsmote",
                "model": MODEL_NAME,
                "model_id": MODEL_ID,
                "seeds": SEEDS,
                "original_embeddings_reused_without_recomputation": True,
                "mlsmote": {
                    "k_neighbors": 5,
                    "passes": transformer_smote_module().RESAMPLING_PASSES,
                    "distance": "Euclidean",
                    "minority_definition": "IRLbl > current MeanIR (recomputed each pass)",
                    "feature_rule": "seed + gap * (neighbor - seed), 0 < gap < 1",
                    "label_rule": "strict majority over seed plus five neighbors; at least 4 of 6",
                    "resampling_rule": (
                        f"{transformer_smote_module().RESAMPLING_PASSES} iterative passes; "
                        "recompute IRLbl > MeanIR after each pass"
                    ),
                },
                "downstream_head": HEAD_CONFIG,
                "threshold_selection": THRESHOLD_RULE,
                "bootstrap_plan_sha256": benchmark.sha256(bootstrap_path),
                "seed_manifests": manifests,
            },
        )
        benchmark.write_json(
            results / "llama32_3b_smote_validation_checks.json",
            {
                "status": "passed",
                "original_seeds_complete": SEEDS,
                "original_embeddings_reused_without_recomputation": True,
                "expected_rows": benchmark.EXPECTED_ROWS,
                "passes": transformer_smote_module().RESAMPLING_PASSES,
                "initial_minority_labels": resampling[0]["initial_minority_labels"],
                "minority_labels_by_seed": {
                    item["run_id"]: item["minority_labels"] for item in resampling
                },
                "synthetic_rows_by_seed": {
                    item["run_id"]: item["synthetic_rows"] for item in resampling
                },
                "validation_test_embeddings_untouched": True,
                "shared_bootstrap_exact_reuse": True,
                "paired_seed_and_draw_alignment": True,
                "original_head_config_exact_match": True,
                "llama_or_peft_loaded": False,
            },
        )
        benchmark.write_json(
            overall,
            {
                "status": "complete",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "model": MODEL_NAME,
                "model_id": MODEL_ID,
                "seeds": SEEDS,
            },
        )
        print("Llama SMOTE aggregate finalization complete", flush=True)
    finally:
        release_finalize_lock(lock)


def smote_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the classifier with MLSMOTE on frozen Llama embeddings."
    )
    parser.add_argument("--original-output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-plan", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    return parser


def smote_main() -> None:
    args = smote_parser().parse_args()
    for name in ("original_output", "output_dir", "bootstrap_plan", "seed"):
        require(getattr(args, name) is not None, f"--{name.replace('_', '-')} is required")
    require(args.seed in SEEDS, "seed must be one of 42, 43, 44, 45, 46")
    require(1 <= args.jobs <= 8, "jobs must be 1-8")
    args.original_output = args.original_output.resolve()
    args.output_dir = args.output_dir.resolve()
    args.bootstrap_plan = args.bootstrap_plan.resolve()
    require(args.original_output != args.output_dir, "SMOTE output must differ from Original")
    require(
        not args.output_dir.is_relative_to(Path(__file__).resolve().parents[1]),
        "Set the output directory outside the source tree.",
    )
    validate_llama_original(args.original_output)
    for child in ("results", "predictions", "artifacts", "logs"):
        (args.output_dir / child).mkdir(parents=True, exist_ok=True)
    run_smote_seed(args)


if __name__ == "__main__":
    smote_main()
