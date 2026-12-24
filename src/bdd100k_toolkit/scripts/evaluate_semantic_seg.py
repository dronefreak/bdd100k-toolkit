r"""
`bdd100k-evaluate`: evaluate a trained segmentation model.

Scores the canonical ``valid`` split (the official val) at label resolution, with the
same metrics as the pretrained models. ``--checkpoint`` also takes other people's SMP
weights with the same classes, stored plain or under ``state_dict``.
With ``--hf-model`` it scores a pretrained Hugging Face model instead (see
``evaluate_semantic_seg_pretrained``).

Usage:
  bdd100k-evaluate --checkpoint <run>/model.pt \
      --dataset bdd100k-semantic-seg --data-dir /path/to/canonical_out \
      --architecture Unet --encoder-name resnet34
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from bdd100k_toolkit.cli import find_option
from bdd100k_toolkit.segmentation.semantic import get_spec, list_datasets
from bdd100k_toolkit.scripts.evaluate_semantic_seg_pretrained import print_report
from bdd100k_toolkit.segmentation.semantic.trainer import (
    ImageMaskDataset,
    load_weights,
    score,
)
from bdd100k_toolkit.utils.console import RichConsoleManager
from bdd100k_toolkit.utils.miou import segmentation_report


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a BDD100K-Toolkit semantic segmentation model."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a trained .pt")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list_datasets(),
        help="Registered dataset key (determines class names/count)",
    )
    parser.add_argument(
        "--data-dir", required=True, help="Canonical segmentation root (has valid/)"
    )
    parser.add_argument("--architecture", default="Unet")
    parser.add_argument("--encoder-name", default="resnet34")
    parser.add_argument(
        "--split",
        default="valid",
        help="Split to evaluate (default: valid, the official val; test has no masks)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=512, help="Input height (aspect kept)"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write metrics.json (default: alongside checkpoint)",
    )
    return parser.parse_args()


def main() -> None:
    """Run semantic segmentation evaluation and print/save per-class IoU + mIoU."""
    if find_option(sys.argv[1:], "--hf-model") is not None:
        from bdd100k_toolkit.scripts import evaluate_semantic_seg_pretrained

        evaluate_semantic_seg_pretrained.main()
        return
    import segmentation_models_pytorch as smp
    from torch.utils.data import DataLoader

    args = parse_args()
    console = RichConsoleManager.get_console()
    console.print(
        "\n[bold green]BDD100K-Toolkit Semantic Segmentation Evaluation[/bold green]"
    )
    console.print(f"  Checkpoint: {args.checkpoint}")
    console.print(f"  Data dir: {args.data_dir}\n")

    spec = get_spec(args.dataset)
    model_cls = getattr(smp, args.architecture)
    model = model_cls(
        encoder_name=args.encoder_name,
        encoder_weights=None,
        classes=spec.num_classes,
        activation=None,
    )
    load_weights(model, args.checkpoint)
    model = model.to(args.device)

    dataset = ImageMaskDataset(
        Path(args.data_dir) / args.split, imgsz=args.imgsz, native_masks=True
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    confusion = score(model, loader, spec.num_classes, args.device)
    report = segmentation_report(confusion, spec.classes, spec.categories)
    report.update(
        input_height=args.imgsz,
        num_images=len(dataset),
        confusion_matrix=confusion.tolist(),
    )
    print_report(report)

    output_dir = (
        Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
