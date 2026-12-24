from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import bdd100k_toolkit
import pytest
from bdd100k_toolkit.detection.rfdetr import (
    build_model_kwargs,
    build_training_kwargs,
    is_rfdetr,
    normalize_model_name,
    read_training_resolution,
)
from hydra import compose, initialize_config_dir


def _cfg(*overrides: str):
    configs = Path(bdd100k_toolkit.__file__).parent / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(configs)):
        return compose(
            config_name="config_detection_rfdetr",
            overrides=["dataset.dataset_dir=/data/coco", *overrides],
        )


def test_model_name_aliases() -> None:
    assert normalize_model_name("Nano") == "rfdetr-nano"
    assert normalize_model_name("rfdetr_small") == "rfdetr-small"
    assert normalize_model_name("RFDETRNano") == "rfdetr-nano"
    assert normalize_model_name("rfdetr-medium") == "rfdetr-medium"
    assert is_rfdetr("rfdetr-medium")
    assert not is_rfdetr("yolo11n")
    assert not is_rfdetr(None)


def test_kwargs_follow_config() -> None:
    cfg = _cfg("model.resolution=640", "training.batch_size=8")
    model_kwargs = build_model_kwargs(cfg, "cuda")
    assert model_kwargs == {"device": "cuda", "num_classes": 10, "resolution": 640}
    kwargs = build_training_kwargs(cfg, "cuda")
    assert kwargs["batch_size"] == 8
    assert kwargs["dataset_dir"] == "/data/coco"
    assert kwargs["resolution"] == 640
    assert "resume" not in kwargs
    assert build_training_kwargs(_cfg(), "cuda")["batch_size"] == "auto"


def test_read_training_resolution(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint_best_total.pth"
    assert read_training_resolution(checkpoint) is None
    (tmp_path / "training_config.json").write_text(
        json.dumps({"model_config": {"resolution": 576}})
    )
    assert read_training_resolution(checkpoint) == 576


def test_unknown_model_is_rejected() -> None:
    from bdd100k_toolkit.detection.rfdetr import load_model_class

    with pytest.raises(ValueError, match="Unsupported RF-DETR model"):
        load_model_class("rfdetr-huge")


def test_detector_runs_an_rfdetr_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from bdd100k_toolkit.detection import predict
    from PIL import Image

    class FakeModel:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def predict(self, image: Image.Image, threshold: float, **_: object):
            assert threshold == 0.4
            return type(
                "Found",
                (),
                {
                    "xyxy": np.array([[1.0, 2.0, 30.0, 40.0]]),
                    "confidence": np.array([0.9]),
                    "class_id": np.array([2]),
                },
            )()

    seen: dict[str, str] = {}

    def fake_loader(name: str) -> type[FakeModel]:
        seen["name"] = name
        return FakeModel

    monkeypatch.setattr(
        "bdd100k_toolkit.detection.rfdetr.load_model_class", fake_loader
    )
    run = tmp_path / "rfdetr-nano"
    run.mkdir()
    checkpoint = run / "checkpoint_best_total.pth"
    checkpoint.write_bytes(b"x")
    with pytest.raises(ValueError, match="training_config.json"):
        predict.Detector(checkpoint, "cpu")
    (run / "training_config.json").write_text(
        json.dumps(
            {
                "class_names": ["person", "rider", "car"],
                "num_classes": 3,
                "model_config": {"model_name": "RFDETRNano", "resolution": 576},
            }
        )
    )
    detector = predict.Detector(checkpoint, "cpu", conf=0.4)
    found = detector.predict(Image.new("RGB", (64, 64)))
    assert seen["name"] == "RFDETRNano"
    assert detector.model_name == "rfdetr-nano"
    assert found.boxes == [(1.0, 2.0, 30.0, 40.0)]
    assert found.counts() == {"car": 1}


def test_precision_and_recall_match_the_ultralytics_validator() -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch
    from bdd100k_toolkit.scripts.evaluate_detection_rfdetr import (
        best_f1_operating_point,
        match_predictions,
    )
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class, box_iou

    rng = np.random.default_rng(0)
    predictions, targets, expected = [], [], []
    for image in range(40):
        n = 0 if image == 0 else int(rng.integers(1, 12))  # image 0 has no labels
        corner = rng.uniform(0, 200, (n, 2))
        boxes = np.concatenate([corner, corner + rng.uniform(20, 80, (n, 2))], axis=1)
        # Skewed classes, so macro and micro averages differ.
        classes = rng.choice(3, n, p=[0.8, 0.15, 0.05])
        extra = rng.uniform(0, 100, (10, 4)) + [0, 0, 100, 100]
        found = np.concatenate([boxes, boxes, extra])
        found += rng.normal(0, 4, found.shape)
        found_classes = np.concatenate([classes, classes, rng.integers(0, 3, 10)])
        confidence = np.sort(rng.uniform(0, 1, len(found)))[::-1].copy()
        predictions.append(
            SimpleNamespace(xyxy=found, class_id=found_classes, confidence=confidence)
        )
        targets.append(SimpleNamespace(xyxy=boxes, class_id=classes))
        theirs = BaseValidator.match_predictions(
            cast(Any, SimpleNamespace(iouv=torch.tensor([0.5]))),
            torch.as_tensor(found_classes),
            torch.as_tensor(classes),
            box_iou(torch.as_tensor(boxes).float(), torch.as_tensor(found).float()),
        ).numpy()
        expected.append(theirs)
        assert (match_predictions(predictions[-1], targets[-1]) == theirs[:, 0]).all()
    reference = ap_per_class(
        np.concatenate(expected),
        np.concatenate([p.confidence for p in predictions]),
        np.concatenate([p.class_id for p in predictions]),
        np.concatenate([t.class_id for t in targets]),
    )
    threshold, precision, recall = best_f1_operating_point(predictions, targets)
    assert 0.0 < threshold < 1.0
    assert precision == pytest.approx(reference[2].mean())
    assert recall == pytest.approx(reference[3].mean())
