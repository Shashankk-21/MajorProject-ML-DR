import numpy as np
import pytest

from evaluation import metrics
from evaluation.export_validation import (
    HISTORICAL_TRANSFORM_CONFIG,
    HISTORICAL_TRANSFORM_SOURCE_SHA256,
    _get_historical_eval_transforms,
    compare_validation_exports,
    filter_validation_manifest,
    fixed_five_class_macro_f1,
    historical_transform_semantic_sha256,
    validate_inference_alignment,
    validate_paired_prediction_tables,
)


def _pandas_or_skip():
    try:
        import pandas as pd
    except (ImportError, OSError) as exc:
        pytest.skip(f"pandas is unavailable in this runtime: {exc}")
    return pd


def _manifest(pd):
    return pd.DataFrame(
        {
            "image_id": ["val-1", "test-1", "train-1"],
            "cached_image_path": ["val.png", "test.png", "train.png"],
            "patient_id": ["p1", "p2", "p3"],
            "label": [1, 4, 0],
            "split": ["val", "test", "train"],
        }
    )


def test_validation_filter_excludes_test_and_train_rows():
    pd = _pandas_or_skip()
    filtered = filter_validation_manifest(_manifest(pd), "APTOS")

    assert filtered["image_id"].tolist() == ["val-1"]
    assert set(filtered["split"]) == {"val"}
    assert "test-1" not in set(filtered["image_id"])


def test_validation_filter_fails_when_validation_rows_are_missing():
    pd = _pandas_or_skip()
    manifest = _manifest(pd).query("split != 'val'")

    with pytest.raises(ValueError, match="no validation rows"):
        filter_validation_manifest(manifest, "APTOS")


def test_fixed_five_class_macro_f1_counts_absent_grades_as_zero():
    targets = np.array([0, 0])
    predictions = np.array([0, 0])

    assert fixed_five_class_macro_f1(targets, predictions) == pytest.approx(0.2)
    assert metrics.macro_f1(targets, predictions) == pytest.approx(1.0)


def test_confusion_matrix_rows_are_true_class_and_columns_predicted_class():
    matrix = metrics.confusion([0, 1, 1], [1, 1, 0])

    assert matrix[0, 1] == 1
    assert matrix[1, 0] == 1
    assert matrix[1, 1] == 1
    assert matrix.sum() == 3


def test_inference_alignment_rejects_reordered_or_mismatched_labels():
    pd = _pandas_or_skip()
    rows = pd.DataFrame({"image_id": ["first", "second"], "label": [1, 2]})

    with pytest.raises(RuntimeError, match="target order"):
        validate_inference_alignment(rows, np.zeros((2, 5)), np.array([2, 1]))

    assert validate_inference_alignment(rows, np.zeros((2, 5)), np.array([1, 2])).tolist() == [
        "first",
        "second",
    ]


def _predictions(labels=(0, 1)):
    pd = _pandas_or_skip()
    return pd.DataFrame(
        {
            "client": ["APTOS", "APTOS"],
            "image_id": ["a", "b"],
            "patient_id": ["p1", "p2"],
            "label": list(labels),
            "pred": [0, 1],
            **{f"prob_{grade}": [0.2] * 2 for grade in range(5)},
        }
    )


def test_paired_bootstrap_input_requires_same_image_keys_and_labels():
    with pytest.raises(ValueError, match="identical"):
        validate_paired_prediction_tables(_predictions(), _predictions().assign(image_id=["a", "c"]))

    with pytest.raises(ValueError, match="labels"):
        validate_paired_prediction_tables(_predictions(), _predictions(labels=(1, 1)))

    with pytest.raises(ValueError, match="duplicate"):
        validate_paired_prediction_tables(
            _predictions(), _predictions().assign(image_id=["a", "a"])
        )


def test_paired_bootstrap_uses_fixed_five_class_macro_f1(tmp_path):
    pd = _pandas_or_skip()
    a_path, b_path = tmp_path / "a.csv", tmp_path / "b.csv"
    frames_a, frames_b = [], []
    for client in ("APTOS", "IDRiD", "Messidor-2", "EyePACS"):
        frame_a = _predictions().assign(
            client=client,
            image_id=[f"{client}-a", f"{client}-b"],
            patient_id=[f"{client}-p1", f"{client}-p2"],
        )
        frames_a.append(frame_a)
        frames_b.append(frame_a.assign(pred=[1, 0]))
    pd.concat(frames_a, ignore_index=True).to_csv(a_path, index=False)
    pd.concat(frames_b, ignore_index=True).to_csv(b_path, index=False)

    result = compare_validation_exports(a_path, b_path, n=20, seed=7)

    assert set(result["groups"]) == {"POOLED", "APTOS", "IDRiD", "Messidor-2", "EyePACS"}
    pooled = result["groups"]["POOLED"]
    assert pooled["n_resamples"] == 20
    assert pooled["n_units"] == 8


def test_historical_transform_configuration_and_hash_are_pinned():
    assert HISTORICAL_TRANSFORM_CONFIG["transforms"] == [
        {"name": "Normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        {"name": "ToTensorV2"},
    ]
    assert HISTORICAL_TRANSFORM_SOURCE_SHA256 == (
        "64bc7aa7bf9c5f2d35c014932e3612327e130bd08b7d592b2a124f7d71416985"
    )
    assert historical_transform_semantic_sha256() == (
        "d14f557372e4369e2a9dea1cb4a903e5625a270d6b0ce531efcd011934f8e0cd"
    )
    normalize = _get_historical_eval_transforms().transforms[0]
    assert tuple(normalize.mean) == (0.485, 0.456, 0.406)
    assert tuple(normalize.std) == (0.229, 0.224, 0.225)
