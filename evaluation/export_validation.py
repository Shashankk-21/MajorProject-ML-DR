"""Export validation predictions for the two historical centralized runs.

This diagnostic exporter is intentionally validation-only. It does not import
the final test-set evaluator and never accepts a split selection from the CLI.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from evaluation import bootstrap as B

CLIENTS = ("APTOS", "IDRiD", "Messidor-2", "EyePACS")
NUM_CLASSES = 5
VALIDATION_SPLIT = "val"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HISTORICAL_TRANSFORM_CONFIG = {
    "transforms": [
        {"name": "Normalize", "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        {"name": "ToTensorV2"},
    ]
}
HISTORICAL_TRANSFORM_SOURCE_SHA256 = "64bc7aa7bf9c5f2d35c014932e3612327e130bd08b7d592b2a124f7d71416985"
HISTORICAL_OFFLINE_PREPROCESSING_SHA256 = {
    "preprocessing/build_dataset.py": "2ad63ad507f9a7d6804a92431a7ae58d8892fc07d95b312256bf5a14df7311ee",
    "preprocessing/image_processing.py": "b13f02c8588653f828c97ca006335a7d390e4b44624326585308fe77d3258c36",
}
DEFAULT_TOLERANCE = 1e-3

HISTORICAL_RUNS: Dict[str, Dict[str, Any]] = {
    "original": {
        "wandb_run_id": "60215f66",
        "training_source_commit": "c61bf22950383b0e6c8fd6392aca18eb3d839ec1",
        "best_epoch": 9,
        "validation_macro_f1": 0.5240916834721385,
        "checkpoint": Path("/data/checkpoints/exp1-centralized/best_centralized.pt"),
    },
    "augmentation-lite": {
        "wandb_run_id": "1aa62017",
        "training_source_commit": "e866e046787159d30a5030ba24b2f95650a785f3",
        "best_epoch": 5,
        "validation_macro_f1": 0.5220471856051849,
        "checkpoint": Path("/data/checkpoints/exp1-aug-lite-v1/exp1-centralized/best_centralized.pt"),
    },
}


def historical_transform_semantic_sha256() -> str:
    """Hash the semantic evaluation transform, not its current implementation defaults."""
    encoded = json.dumps(
        HISTORICAL_TRANSFORM_CONFIG, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _get_historical_eval_transforms() -> Any:
    from preprocessing.augmentation import get_eval_transforms

    return get_eval_transforms(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def filter_validation_manifest(manifest: Any, client: str) -> Any:
    """Return only validation rows and fail loudly for missing validation data."""
    required = ("image_id", "cached_image_path", "patient_id", "label", "split")
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"{client}: manifest lacks required columns {missing}")
    validation = manifest.loc[manifest["split"] == VALIDATION_SPLIT].copy().reset_index(drop=True)
    if validation.empty:
        raise ValueError(f"{client}: manifest has no validation rows (split == 'val')")
    if not bool((validation["split"] == VALIDATION_SPLIT).all()):
        raise AssertionError(f"{client}: non-validation rows passed to the inference Dataset")
    if validation["image_id"].isna().any() or validation["label"].isna().any():
        raise ValueError(f"{client}: validation rows contain a missing image_id or label")
    if validation["image_id"].astype(str).duplicated().any():
        raise ValueError(f"{client}: validation manifest has duplicate image_id values")
    return validation


def fixed_five_class_macro_f1(targets: Any, predictions: Any) -> float:
    """Training selection metric: absent grades contribute zero to all-five macro-F1."""
    from sklearn.metrics import f1_score

    y_true = np.asarray(targets)
    y_pred = np.asarray(predictions)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("targets and predictions must be aligned 1-D arrays")
    if y_true.size == 0:
        raise ValueError("cannot calculate macro-F1 without validation rows")
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=np.arange(5),
            zero_division=0,
        )
    )


def validate_inference_alignment(
    validation_rows: Any, logits: Any, targets: Any
) -> np.ndarray:
    """Verify sequential inference output agrees row-for-row with manifest keys and labels."""
    values = np.asarray(logits)
    actual_targets = np.asarray(targets)
    expected_targets = validation_rows["label"].to_numpy()
    if values.shape != (len(validation_rows), NUM_CLASSES):
        raise RuntimeError(
            f"inference logits have shape {values.shape}; expected {(len(validation_rows), NUM_CLASSES)}"
        )
    if actual_targets.shape != (len(validation_rows),):
        raise RuntimeError(
            f"inference targets have shape {actual_targets.shape}; expected {(len(validation_rows),)}"
        )
    if not np.array_equal(actual_targets, expected_targets.astype(actual_targets.dtype)):
        raise RuntimeError("inference target order does not match the filtered validation manifest")
    if not np.isfinite(values).all():
        raise RuntimeError("inference logits contain non-finite values")
    return validation_rows["image_id"].astype(str).to_numpy()


def validate_paired_prediction_tables(pred_a: Any, pred_b: Any) -> None:
    """Require identical composite image keys and labels before paired resampling."""
    required = ("client", "image_id", "label", "pred", "patient_id")
    for name, frame in (("A", pred_a), ("B", pred_b)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"predictions {name} lacks required columns {missing}")
    keys_a = list(zip(pred_a["client"].astype(str), pred_a["image_id"].astype(str)))
    keys_b = list(zip(pred_b["client"].astype(str), pred_b["image_id"].astype(str)))
    if len(set(keys_a)) != len(keys_a) or len(set(keys_b)) != len(keys_b):
        raise ValueError("duplicate (client, image_id) keys in a predictions file")
    if set(keys_a) != set(keys_b):
        raise ValueError("the two exports do not contain identical (client, image_id) keys")
    labels_a = dict(zip(keys_a, pred_a["label"].astype(int)))
    labels_b = dict(zip(keys_b, pred_b["label"].astype(int)))
    if labels_a != labels_b:
        raise ValueError("the two exports disagree on validation labels")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _check_checkpoint_metadata(
    metadata: Mapping[str, Any], experiment: str, expected_manifest_hashes: Mapping[str, str]
) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    spec = HISTORICAL_RUNS[experiment]
    run_config = metadata.get("run_config")
    extra = metadata.get("extra")
    if not isinstance(run_config, Mapping) or not isinstance(extra, Mapping):
        raise ValueError("checkpoint must contain mapping-valued run_config and extra metadata")
    expected_config = {
        "experiment_id": "exp1",
        "model_name": "coatnet_1_rw_224",
        "lora_rank": 32,
        "lora_alpha": 64,
        "img_size": 224,
        "num_classes": NUM_CLASSES,
        "seed": 42,
    }
    mismatches = [
        f"{key}: expected {expected!r}, found {run_config.get(key)!r}"
        for key, expected in expected_config.items()
        if run_config.get(key) != expected
    ]
    if metadata.get("wandb_run_id") != spec["wandb_run_id"]:
        mismatches.append(
            f"wandb_run_id: expected {spec['wandb_run_id']!r}, found {metadata.get('wandb_run_id')!r}"
        )
    try:
        epoch = int(extra["epoch"])
        stored_score = float(extra["best_val_macro_f1"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"checkpoint lacks valid best epoch/validation macro-F1 metadata: {exc}") from exc
    if epoch != spec["best_epoch"]:
        mismatches.append(f"best epoch: expected {spec['best_epoch']}, found {epoch}")
    if not math.isfinite(stored_score) or not math.isclose(
        stored_score, spec["validation_macro_f1"], rel_tol=0.0, abs_tol=1e-12
    ):
        mismatches.append(
            "stored best validation macro-F1 does not match the historical experiment "
            f"({stored_score!r} vs {spec['validation_macro_f1']!r})"
        )
    stored_hashes = run_config.get("manifest_sha256")
    if not isinstance(stored_hashes, Mapping) or set(stored_hashes) != set(CLIENTS):
        mismatches.append("run_config must contain manifest_sha256 for exactly the four historical clients")
    else:
        for client in CLIENTS:
            value = stored_hashes.get(client)
            if not isinstance(value, str) or len(value) != 64:
                mismatches.append(f"{client}: invalid checkpoint manifest SHA-256 {value!r}")
            elif value != expected_manifest_hashes[client]:
                mismatches.append(
                    f"{client}: manifest SHA-256 differs from the checkpoint "
                    f"({expected_manifest_hashes[client]} != {value})"
                )
    if mismatches:
        raise ValueError("checkpoint is not the expected historical experiment:\n  " + "\n  ".join(mismatches))
    return run_config, extra


def _load_model(checkpoint_path: Path, run_config: Mapping[str, Any], device: Any) -> Tuple[Any, Dict[str, Any]]:
    import torch

    from models.coatnet_lora import create_coatnet_lora_model
    from utils.checkpoint import load_checkpoint

    model = create_coatnet_lora_model(
        lora_rank=int(run_config["lora_rank"]),
        lora_alpha=int(run_config["lora_alpha"]),
        num_classes=int(run_config["num_classes"]),
        img_size=int(run_config["img_size"]),
        pretrained=True,
    )
    expected = {
        key: run_config[key]
        for key in (
            "experiment_id", "model_name", "lora_rank", "lora_alpha",
            "img_size", "num_classes", "seed", "manifest_sha256",
        )
    }
    checkpoint = load_checkpoint(
        str(checkpoint_path), model=model, expected_config=expected, map_location="cpu"
    )
    model.to(device)
    model.eval()
    checkpoint["model_params"] = {
        "model_name": run_config["model_name"],
        "lora_rank": run_config["lora_rank"],
        "lora_alpha": run_config["lora_alpha"],
        "img_size": run_config["img_size"],
        "num_classes": run_config["num_classes"],
    }
    return model, checkpoint


def run_validation_inference(
    model: Any,
    manifest_paths: Mapping[str, Path],
    *,
    batch_size: int,
    num_workers: int,
    device: Any,
) -> Any:
    """Run deterministic, sequential inference over filtered validation rows only."""
    import pandas as pd
    from torch.utils.data import DataLoader, SequentialSampler

    from preprocessing.dataset import DRDataset
    from training.local_trainer import run_validation_epoch

    frames = []
    historical_transform = _get_historical_eval_transforms()
    for client in CLIENTS:
        path = manifest_paths[client]
        manifest = pd.read_csv(path)
        validation = filter_validation_manifest(manifest, client)
        if not bool((validation["split"] == VALIDATION_SPLIT).all()):
            raise AssertionError(f"{client}: inference Dataset contains a non-validation row")
        dataset = DRDataset(validation, split="val", transform=historical_transform)
        if not bool((dataset.data["split"] == VALIDATION_SPLIT).all()):
            raise AssertionError(f"{client}: DRDataset contains a non-validation row")
        if not np.array_equal(
            dataset.data["image_id"].astype(str).to_numpy(),
            validation["image_id"].astype(str).to_numpy(),
        ):
            raise RuntimeError(f"{client}: DRDataset changed validation manifest image order")
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=SequentialSampler(dataset),
            shuffle=False,
            num_workers=num_workers,
        )
        _loss, logits, targets = run_validation_epoch(model, loader, device)
        image_ids = validate_inference_alignment(dataset.data, logits, targets)
        logits = np.asarray(logits, dtype=np.float64)
        probabilities = _softmax(logits)
        frame = pd.DataFrame(
            {
                "client": client,
                "image_id": image_ids,
                "patient_id": dataset.data["patient_id"].to_numpy(),
                "label": dataset.data["label"].astype(int).to_numpy(),
                "pred": logits.argmax(axis=1).astype(int),
            }
        )
        for grade in range(NUM_CLASSES):
            frame[f"logit_{grade}"] = logits[:, grade]
            frame[f"prob_{grade}"] = probabilities[:, grade]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _group_metrics(frame: Any) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

    labels = np.arange(NUM_CLASSES)
    targets = frame["label"].to_numpy(dtype=np.int64)
    predictions = frame["pred"].to_numpy(dtype=np.int64)
    if targets.size == 0:
        raise ValueError("cannot calculate metrics for an empty validation group")
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, zero_division=0
    )
    confusion = confusion_matrix(targets, predictions, labels=labels)
    return {
        "n": int(targets.size),
        "training_selection_macro_f1": fixed_five_class_macro_f1(targets, predictions),
        "defined_classes_macro_f1": float(np.mean(f1[support > 0])) if np.any(support > 0) else float("nan"),
        "accuracy": float(accuracy_score(targets, predictions)),
        "qwk": float(cohen_kappa_score(targets, predictions, labels=labels, weights="quadratic")),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "confusion": confusion.astype(int).tolist(),
    }


def compute_validation_results(predictions: Any) -> Dict[str, Any]:
    results = {}
    for client in (*CLIENTS, "POOLED"):
        frame = predictions if client == "POOLED" else predictions[predictions["client"] == client]
        results[client] = _group_metrics(frame)
    return results


def _provenance(repo_root: Path, checkpoint_path: Path, manifest_paths: Mapping[str, Path]) -> Dict[str, Any]:
    manifest_hashes = {client: _sha256_file(manifest_paths[client]) for client in CLIENTS}
    current_offline_hashes = {
        relative: _sha256_file(repo_root / Path(relative))
        for relative in HISTORICAL_OFFLINE_PREPROCESSING_SHA256
    }
    return {
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "manifest_sha256": manifest_hashes,
        "historical_offline_preprocessing_sha256": HISTORICAL_OFFLINE_PREPROCESSING_SHA256,
        "current_workspace_offline_preprocessing_sha256": current_offline_hashes,
        "historical_transform": HISTORICAL_TRANSFORM_CONFIG,
        "historical_transform_semantic_sha256": historical_transform_semantic_sha256(),
        "historical_transform_source_ast_sha256": HISTORICAL_TRANSFORM_SOURCE_SHA256,
        "exporter_git_commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "export_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def _acceptance(metrics: Mapping[str, Any], checkpoint_score: float, historical_score: float, tolerance: float) -> Dict[str, Any]:
    actual = float(metrics["POOLED"]["training_selection_macro_f1"])
    checkpoint_diff = actual - checkpoint_score
    historical_diff = actual - historical_score
    return {
        "metric": "sklearn_f1_score_macro_labels_0_to_4_zero_division_0",
        "actual_pooled_validation_macro_f1": actual,
        "tolerance": tolerance,
        "checkpoint_best_validation_macro_f1": checkpoint_score,
        "checkpoint_difference": checkpoint_diff,
        "checkpoint_pass": abs(checkpoint_diff) <= tolerance,
        "historical_wandb_best_validation_macro_f1": historical_score,
        "historical_difference": historical_diff,
        "historical_pass": abs(historical_diff) <= tolerance,
        "passed": abs(checkpoint_diff) <= tolerance and abs(historical_diff) <= tolerance,
    }


def _write_export(out_root: Path, run_id: str, predictions: Any, metrics: Mapping[str, Any], results: Dict[str, Any]) -> Path:
    import pandas as pd

    output_dir = out_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False, float_format="%.10g")
    clients_and_pooled = (*CLIENTS, "POOLED")
    pd.DataFrame(
        [
            {
                "client": client,
                "n": metrics[client]["n"],
                "training_selection_macro_f1": metrics[client]["training_selection_macro_f1"],
                "defined_classes_macro_f1": metrics[client]["defined_classes_macro_f1"],
                "accuracy": metrics[client]["accuracy"],
                "qwk": metrics[client]["qwk"],
            }
            for client in clients_and_pooled
        ]
    ).to_csv(output_dir / "per_client_metrics.csv", index=False, float_format="%.10g")
    per_class = []
    confusion_dir = output_dir / "confusion_matrices"
    confusion_dir.mkdir()
    for client in clients_and_pooled:
        group = metrics[client]
        for grade in range(NUM_CLASSES):
            per_class.append(
                {
                    "client": client,
                    "class": grade,
                    "precision": group["precision"][grade],
                    "recall": group["recall"][grade],
                    "f1": group["f1"][grade],
                    "support": group["support"][grade],
                }
            )
        matrix = pd.DataFrame(
            group["confusion"],
            index=pd.Index(range(NUM_CLASSES), name="true_class"),
            columns=[f"predicted_{grade}" for grade in range(NUM_CLASSES)],
        )
        matrix.to_csv(confusion_dir / f"{client}.csv")
    pd.DataFrame(per_class).to_csv(output_dir / "per_class_metrics.csv", index=False, float_format="%.10g")
    (output_dir / "results.json").write_text(
        json.dumps(_jsonable(results), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    acceptance = results["acceptance"]
    lines = [
        f"# Validation prediction export: {results['experiment']}",
        "",
        f"- W&B run: `{results['wandb_run_id']}`",
        f"- Best checkpoint epoch: {results['checkpoint']['best_epoch']}",
        f"- Pooled fixed-five-class training-selection macro-F1: {acceptance['actual_pooled_validation_macro_f1']:.10f}",
        f"- Checkpoint-score difference: {acceptance['checkpoint_difference']:+.10f} "
        f"(pass: {acceptance['checkpoint_pass']})",
        f"- Historical W&B-score difference: {acceptance['historical_difference']:+.10f} "
        f"(pass: {acceptance['historical_pass']})",
        f"- Acceptance tolerance: {acceptance['tolerance']}",
        f"- Overall acceptance: **{'PASS' if acceptance['passed'] else 'FAIL'}**",
        "",
        "Metrics use `sklearn.metrics.f1_score(..., average='macro', labels=np.arange(5), zero_division=0)` "
        "for training selection. `defined_classes_macro_f1` is reported separately.",
        "Only validation rows (`split == 'val'`) were passed to the inference Dataset.",
        "",
        "## Per-client metrics",
        "",
        "| client | validation images | training-selection macro-F1 | defined-class macro-F1 | accuracy | QWK |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for client in clients_and_pooled:
        row = metrics[client]
        lines.append(
            f"| {client} | {row['n']} | {row['training_selection_macro_f1']:.6f} | "
            f"{row['defined_classes_macro_f1']:.6f} | {row['accuracy']:.6f} | {row['qwk']:.6f} |"
        )
    lines.extend(["", "## Provenance", "", f"- Exporter Git commit: `{results['provenance']['exporter_git_commit']}`"])
    lines.append(f"- Export timestamp (UTC): `{results['provenance']['export_timestamp_utc']}`")
    lines.append(f"- Semantic transform SHA-256: `{results['provenance']['historical_transform_semantic_sha256']}`")
    lines.append(f"- Historical transform source AST SHA-256: `{HISTORICAL_TRANSFORM_SOURCE_SHA256}`")
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir


def export_validation(
    experiment: str,
    *,
    checkpoint_path: Path,
    manifest_root: Path,
    output_root: Path,
    device_name: Optional[str] = None,
    batch_size: int = 64,
    num_workers: int = 0,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Path:
    import pandas as pd
    import torch

    if experiment not in HISTORICAL_RUNS:
        raise ValueError(f"experiment must be one of {sorted(HISTORICAL_RUNS)}")
    if batch_size < 1 or num_workers < 0 or tolerance < 0:
        raise ValueError("batch_size must be positive, num_workers non-negative, and tolerance non-negative")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"historical checkpoint not found: {checkpoint_path}")
    manifest_paths = {client: manifest_root / f"{client}_manifest.csv" for client in CLIENTS}
    missing = [str(path) for path in manifest_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"manifest file(s) not found: {missing}")

    hashes = {client: _sha256_file(manifest_paths[client]) for client in CLIENTS}
    checkpoint_metadata = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    run_config, extra = _check_checkpoint_metadata(checkpoint_metadata, experiment, hashes)
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device = torch.device(device_name)
    model, loaded = _load_model(checkpoint_path, run_config, device)
    if loaded.get("wandb_run_id") != HISTORICAL_RUNS[experiment]["wandb_run_id"]:
        raise ValueError("loaded checkpoint W&B run ID changed during checkpoint loading")

    predictions = run_validation_inference(
        model, manifest_paths, batch_size=batch_size, num_workers=num_workers, device=device
    )
    metrics = compute_validation_results(predictions)
    spec = HISTORICAL_RUNS[experiment]
    stored_score = float(extra["best_val_macro_f1"])
    acceptance = _acceptance(metrics, stored_score, spec["validation_macro_f1"], tolerance)
    repo_root = Path(__file__).resolve().parents[1]
    provenance = _provenance(repo_root, checkpoint_path, manifest_paths)
    results = {
        "experiment": experiment,
        "wandb_run_id": spec["wandb_run_id"],
        "training_source_commit": spec["training_source_commit"],
        "validation_split": VALIDATION_SPLIT,
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": provenance["checkpoint_sha256"],
            "best_epoch": int(extra["epoch"]),
            "best_validation_macro_f1": stored_score,
            "model_params": loaded["model_params"],
        },
        "provenance": provenance,
        "metrics": metrics,
        "acceptance": acceptance,
        "notes": [
            "Diagnostic-only validation export; the test split was not evaluated.",
            "Predictions are retained regardless of acceptance result.",
        ],
    }
    return _write_export(output_root, spec["wandb_run_id"], predictions, metrics, results)


def compare_validation_exports(
    path_a: Path, path_b: Path, *, n: int = 1000, seed: int = 42
) -> Dict[str, Any]:
    import pandas as pd

    pred_a = pd.read_csv(path_a)
    pred_b = pd.read_csv(path_b)
    validate_paired_prediction_tables(pred_a, pred_b)
    output: Dict[str, Any] = {
        "metric": "fixed-five-class training-selection macro-F1",
        "difference": "original minus augmentation-lite",
        "n_resamples": int(n),
        "seed": int(seed),
        "groups": {},
    }
    groups = ("POOLED", *CLIENTS)
    for client in groups:
        if client == "POOLED":
            a, b = pred_a, pred_b
        else:
            a = pred_a[pred_a["client"].astype(str) == client].reset_index(drop=True)
            b = pred_b[pred_b["client"].astype(str) == client].reset_index(drop=True)
            if a.empty or b.empty:
                raise ValueError(f"both exports must include validation rows for {client}")
        patient_ids = a["patient_id"] if "patient_id" in a.columns else None
        units, kinds = B.make_units(a["client"], a["image_id"], patient_ids)
        result = B.paired_bootstrap_diff(
            a,
            b,
            units,
            lambda targets, predictions, _probabilities: fixed_five_class_macro_f1(
                targets, predictions
            ),
            n=n,
            seed=seed,
        )
        result["unit_kind"] = kinds
        output["groups"][client] = result
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validation-only historical checkpoint exporter.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export validation predictions for one historical run")
    export.add_argument("--experiment", required=True, choices=sorted(HISTORICAL_RUNS))
    export.add_argument("--manifest-root", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True, help="existing output root; run-id directory is created safely")
    export.add_argument("--checkpoint", type=Path, help="override that run's historical checkpoint path")
    export.add_argument("--device", default=None)
    export.add_argument("--batch-size", type=int, default=64)
    export.add_argument("--num-workers", type=int, default=0)
    export.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)

    compare = commands.add_parser("compare", help="paired bootstrap comparison of the two validation exports")
    compare.add_argument("--a", type=Path, required=True, help="original predictions.csv")
    compare.add_argument("--b", type=Path, required=True, help="augmentation-lite predictions.csv")
    compare.add_argument("--n", type=int, default=1000)
    compare.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            checkpoint = args.checkpoint or HISTORICAL_RUNS[args.experiment]["checkpoint"]
            output = export_validation(
                args.experiment,
                checkpoint_path=checkpoint,
                manifest_root=args.manifest_root,
                output_root=args.out,
                device_name=args.device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                tolerance=args.tolerance,
            )
            print(f"wrote validation-only export to {output}")
        else:
            if args.n < 1:
                parser.error("--n must be >= 1")
            print(json.dumps(_jsonable(compare_validation_exports(args.a, args.b, n=args.n, seed=args.seed)), indent=2))
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
