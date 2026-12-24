r"""
`bdd100k-evaluate --model rfdetr-*`: evaluate an RF-DETR detector.

Runs the checkpoint over a canonical COCO split and scores it with
Supervision's mAP. Precision and recall need a real confidence cutoff (RF-DETR
emits a fixed number of low-confidence queries per image, which swamps
precision at threshold 0), so Ultralytics' own ``ap_per_class`` picks it: the
class means at the cutoff (of 1,000) that maximises the mean F1 at IoU 0.5,
the same numbers the YOLO evaluation reports. The output keys match
``evaluate_detection`` so both share the table and ``metrics.json`` writer.

Usage:
  bdd100k-evaluate --dataset bdd100k-detection --model rfdetr-nano \
      --checkpoint <run>/checkpoint_best_total.pth --dataset-dir /path/to/coco_dataset
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bdd100k_toolkit.detection import get_spec, list_datasets
from bdd100k_toolkit.detection.base import COCO_ANNOTATION_FILENAME
from bdd100k_toolkit.detection.rfdetr import (
    load_model_class,
    normalize_model_name,
    read_training_resolution,
)
from bdd100k_toolkit.scripts.evaluate_detection import finalize_metrics
from bdd100k_toolkit.utils.console import RichConsoleManager
from bdd100k_toolkit.utils.device import resolve_device

PR_IOU = 0.5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for RF-DETR evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a BDD100K-Toolkit RF-DETR detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--checkpoint", required=True, help="checkpoint_best_total.pth")
    add("--model", default="rfdetr-nano", help="rfdetr-nano | small | medium | large")
    add("--dataset", required=True, choices=list_datasets(), help="Dataset key")
    add("--dataset-dir", required=True, help="Canonical COCO root (train/valid/test)")
    add("--split", default="test", help="train, valid (official val) or test")
    add("--device", default="auto", help="cuda / cpu / auto")
    add("--resolution", type=int, help="Default: read from training_config.json")
    add("--limit", type=int, help="Only evaluate the first N images (smoke test)")
    add("--output-dir", default="eval_outputs", help="Output directory")
    return parser.parse_args(argv)


def load_split(dataset_dir: Path, split: str) -> Any:
    """Load a COCO split as a Supervision detection dataset."""
    import supervision as sv

    split_dir = dataset_dir / split
    annotations = split_dir / COCO_ANNOTATION_FILENAME
    if not annotations.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {annotations}")
    return sv.DetectionDataset.from_coco(
        images_directory_path=str(split_dir), annotations_path=str(annotations)
    )


def match_predictions(prediction: Any, target: Any) -> np.ndarray:
    """
    Flag the predictions that are true positives at IoU 0.5, like Ultralytics.

    Each prediction goes to its best-overlapping box of the same class, and each
    box keeps its most confident prediction.
    """
    from ultralytics.utils.metrics import box_iou

    correct = np.zeros(len(prediction.xyxy), dtype=bool)
    if not len(prediction.xyxy) or not len(target.xyxy):
        return correct
    iou = box_iou(
        torch.as_tensor(target.xyxy, dtype=torch.float32),
        torch.as_tensor(prediction.xyxy, dtype=torch.float32),
    ).numpy()
    iou = iou * (target.class_id[:, None] == prediction.class_id)
    candidates = np.flatnonzero(iou.max(axis=0) >= PR_IOU)
    candidates = candidates[np.argsort(-prediction.confidence[candidates])]
    _, first = np.unique(iou.argmax(axis=0)[candidates], return_index=True)
    correct[candidates[first]] = True
    return correct


def best_f1_operating_point(
    predictions: list[Any], targets: list[Any]
) -> tuple[float, float, float]:
    """Return ``(threshold, precision, recall)`` as the Ultralytics validator does."""
    from ultralytics.utils.metrics import ap_per_class, smooth

    correct = [
        match_predictions(prediction, target)
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    result = ap_per_class(
        np.concatenate(correct)[:, None],
        np.concatenate([p.confidence for p in predictions]),
        np.concatenate([p.class_id for p in predictions]),
        np.concatenate([t.class_id for t in targets]),
    )
    precision, recall, f1_curve, thresholds = (result[i] for i in (2, 3, 9, 10))
    best = smooth(f1_curve.mean(0), 0.1).argmax()
    return float(thresholds[best]), float(precision.mean()), float(recall.mean())


def evaluate_rfdetr(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate an RF-DETR checkpoint and return metrics in the YOLO key layout."""
    import cv2
    from supervision.metrics import MeanAveragePrecision

    console = RichConsoleManager.get_console()
    kwargs: dict[str, Any] = {
        "device": resolve_device(args.device),
        "pretrain_weights": str(Path(args.checkpoint).resolve()),
        "num_classes": get_spec(args.dataset).num_classes,
    }
    resolution = args.resolution or read_training_resolution(args.checkpoint)
    if resolution:
        kwargs["resolution"] = resolution
        console.print(f"  Resolution: {resolution}")
    else:
        console.print(
            "[yellow]No training_config.json next to the checkpoint: using the model "
            "family default resolution (pass --resolution if it differs).[/yellow]"
        )
    model = load_model_class(args.model)(**kwargs)

    dataset = load_split(Path(args.dataset_dir), args.split)
    total = min(len(dataset), args.limit) if args.limit else len(dataset)
    console.print(
        f"[bold cyan]Evaluating {normalize_model_name(args.model)} on "
        f"{args.split} ({total} images)[/bold cyan]"
    )

    map_metric = MeanAveragePrecision()
    predictions: list[Any] = []
    targets: list[Any] = []
    started = time.perf_counter()
    for index, (_, image, truth) in enumerate(dataset):
        if index >= total:
            break
        # Supervision loads BGR via cv2; RF-DETR only converts PIL inputs to RGB.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = model.predict(rgb, threshold=0.0, include_source_image=False)
        map_metric.update(detections, truth)
        predictions.append(detections)
        targets.append(truth)
    console.print(f"  inference took {time.perf_counter() - started:.1f}s")

    result = map_metric.compute()
    threshold, precision, recall = best_f1_operating_point(predictions, targets)

    categories = json.loads(
        (Path(args.dataset_dir) / args.split / COCO_ANNOTATION_FILENAME).read_text()
    )["categories"]
    names = {int(c["id"]): str(c["name"]) for c in categories}
    per_class = {
        names.get(int(cls), str(cls)): {
            "mAP50": float(ap[0]),
            "mAP50_95": float(np.mean(ap)),
        }
        for cls, ap in zip(result.matched_classes, result.ap_per_class, strict=True)
    }
    metrics: dict[str, Any] = {
        "mAP50": float(result.map50),
        "mAP50_95": float(result.map50_95),
        "mAP75": float(result.map75),
        "precision": precision,
        "recall": recall,
        "pr_confidence_threshold": threshold,
        "small_objects_mAP50_95": _optional(result.small_objects),
        "medium_objects_mAP50_95": _optional(result.medium_objects),
        "large_objects_mAP50_95": _optional(result.large_objects),
        "split": args.split,
        "num_images": total,
        "per_class": per_class,
    }
    return metrics


def _optional(scale: Any) -> float | None:
    return float(scale.map50_95) if scale is not None else None


def main(argv: list[str] | None = None) -> None:
    """Run the RF-DETR evaluation CLI entrypoint."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_rfdetr(args)
    finalize_metrics(args.model, metrics, output_dir)


if __name__ == "__main__":
    main()
