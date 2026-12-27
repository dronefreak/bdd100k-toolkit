"""
Semantic segmentation training via ``segmentation-models-pytorch``.

Unlike classification/detection, Ultralytics has no dense per-pixel
semantic segmentation trainer (its "segment" task is instance segmentation).
``segmentation-models-pytorch`` (SMP) is a small, actively maintained
library providing standard encoder/decoder architectures (Unet,
DeepLabV3+, ...) over a plain PyTorch training loop; this wrapper owns
just the training loop (data loading, optimizer, loss), delegating the
model architecture itself to SMP, the same "delegate, don't reimplement"
approach as ``UltralyticsClassificationTrainer``/``YOLODetectionTrainer``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bdd100k_toolkit.segmentation.semantic.base import IGNORE_INDEX, input_size
from bdd100k_toolkit.utils.console import RichConsoleManager
from bdd100k_toolkit.utils.miou import confusion_matrix, mean_iou

# ImageNet statistics, which SMP's pretrained encoders expect.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageMaskDataset(Dataset):  # type: ignore[type-arg]
    """
    Loads ``images/*.jpg`` + ``masks/*.png`` pairs from a canonical split dir.

    Images are resized to height ``imgsz`` with the aspect ratio kept. Masks follow
    them for training, or stay at label resolution (``native_masks``) for scoring.
    """

    def __init__(
        self, split_dir: str | Path, imgsz: int = 512, native_masks: bool = False
    ) -> None:
        """Initialize the dataset from a canonical ``images/``+``masks/`` split dir."""
        split_dir = Path(split_dir)
        self.image_paths = sorted((split_dir / "images").glob("*.jpg"))
        if not self.image_paths:
            raise FileNotFoundError(f"No .jpg images in {split_dir / 'images'}")
        self.mask_dir = split_dir / "masks"
        self.imgsz = imgsz
        self.native_masks = native_masks

    def __len__(self) -> int:
        """Return the number of image/mask pairs."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and resize one image/mask pair as tensors."""
        image_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{image_path.stem}.png"

        image = Image.open(image_path).convert("RGB")
        mask = np.asarray(Image.open(mask_path))
        target = input_size(image.size, self.imgsz)
        size = (target["width"], target["height"])
        image = image.resize(size, Image.Resampling.BILINEAR)
        if not self.native_masks:
            resized = Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)
            mask = np.asarray(resized)

        image_arr = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
        return (
            torch.from_numpy(image_arr.transpose(2, 0, 1)),
            torch.from_numpy(mask.astype(np.int64)),
        )


def build_model(
    architecture: str,
    encoder_name: str,
    num_classes: int,
    encoder_weights: str | None = None,
) -> torch.nn.Module:
    """
    Create an SMP model that returns logits.

    SegFormer B2 to B5 get the 768-channel decoder of the paper and of the published
    weights (SMP's default, 256, is the one of B0 and B1).
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as err:
        raise ImportError(
            "segmentation-models-pytorch is required for semantic "
            "segmentation. Install with: pip install segmentation-models-pytorch"
        ) from err

    extra: dict[str, Any] = {}
    if architecture == "Segformer" and encoder_name not in {"mit_b0", "mit_b1"}:
        extra["decoder_segmentation_channels"] = 768
    model: torch.nn.Module = getattr(smp, architecture)(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        classes=num_classes,
        activation=None,
        **extra,
    )
    return model


def load_weights(model: torch.nn.Module, checkpoint: str | Path) -> None:
    """
    Load ``checkpoint`` into ``model``.

    Takes a ``.safetensors`` file, or a PyTorch file with a plain state dict or one
    stored under ``state_dict``.
    """
    if Path(checkpoint).suffix == ".safetensors":
        from safetensors.torch import load_file

        model.load_state_dict(load_file(checkpoint))
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))


def score(
    model: torch.nn.Module,
    loader: DataLoader,  # type: ignore[type-arg]
    num_classes: int,
    device: str,
) -> np.ndarray:
    """Return the confusion matrix over ``loader``, at the resolution of its masks."""
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.inference_mode():
        for images, masks in loader:
            logits = torch.nn.functional.interpolate(
                model(images.to(device)),
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            predictions = logits.argmax(dim=1).cpu().numpy()
            confusion += confusion_matrix(
                predictions, masks.numpy(), num_classes, IGNORE_INDEX
            )
    return confusion


class SemanticSegTrainer:
    """Trains semantic segmentation models using ``segmentation-models-pytorch``."""

    def __init__(
        self,
        num_classes: int,
        architecture: str = "Unet",
        encoder_name: str = "resnet34",
        device: str = "cuda",
        checkpoint: str | Path | None = None,
    ) -> None:
        """
        Initialize SemanticSegTrainer.

        Args:
            num_classes: Number of semantic classes (excluding "ignore").
            architecture: SMP model class name, e.g. 'Unet', 'DeepLabV3Plus'.
            encoder_name: SMP encoder backbone name, e.g. 'resnet34'.
            device: Device string ('cuda', 'cpu', ...).
            checkpoint: Weights to start from (same architecture, encoder and
                classes). Default: an ImageNet encoder and a new decoder.

        """
        self.model = build_model(
            architecture,
            encoder_name,
            num_classes,
            encoder_weights=None if checkpoint else "imagenet",
        )
        if checkpoint:
            load_weights(self.model, checkpoint)
        self.num_classes = num_classes
        self.device = device

    def train(  # noqa: PLR0913, PLR0917
        self,
        data_dir: str | Path,
        epochs: int = 50,
        batch_size: int = 8,
        lr: float = 1e-3,
        imgsz: int = 512,
        output_dir: str | Path = "outputs",
        workers: int = 4,
    ) -> dict[str, Any]:
        """
        Train the model on the canonical ``{train,valid}/{images,masks}`` layout.

        Every epoch is scored on ``valid``, and the epoch with the best mIoU is kept.

        Args:
            data_dir: Canonical segmentation root produced by an adapter's
                ``prepare_segmentation`` (must contain ``train/`` and
                ``valid/`` subfolders, each with ``images/``/``masks/``).
            epochs: Number of training epochs.
            batch_size: Batch size.
            lr: Initial learning rate (Adam); it falls linearly to 0 over the run.
            imgsz: Input height, a multiple of 32 (aspect ratio kept).
            output_dir: Where to save the best checkpoint (``model.pt``).
            workers: Number of DataLoader workers.

        Returns:
            dict with keys: 'model_path', 'output_dir', 'final_train_loss',
            'best_miou'.

        """
        data_dir = Path(data_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        train_ds = ImageMaskDataset(data_dir / "train", imgsz=imgsz)
        # Drop a trailing size-1 batch (whenever there's more than one full
        # batch) so BatchNorm never sees a single-sample batch during
        # training.
        drop_last = len(train_ds) > batch_size
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            drop_last=drop_last,
        )
        valid_loader = DataLoader(
            ImageMaskDataset(data_dir / "valid", imgsz=imgsz, native_masks=True),
            batch_size=batch_size,
            num_workers=workers,
        )

        model = self.model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer, total_iters=epochs * len(train_loader)
        )
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

        console = RichConsoleManager.get_console()
        model_path = output_dir / "model.pt"
        final_loss, best_miou = 0.0, -1.0
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for images, masks in train_loader:
                images, masks = images.to(self.device), masks.to(self.device)
                optimizer.zero_grad()
                logits = model(images)
                loss = loss_fn(logits, masks)
                loss.backward()
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())
            final_loss = running_loss / max(1, len(train_loader))

            confusion = score(model, valid_loader, self.num_classes, self.device)
            miou = mean_iou(confusion)["miou"]
            improved = miou > best_miou
            if improved:
                best_miou = miou
                torch.save(model.state_dict(), model_path)
            console.print(
                f"  epoch {epoch}/{epochs}  loss {final_loss:.4f}  "
                f"val mIoU {miou:.4f}{'  (best, saved)' if improved else ''}"
            )

        return {
            "model_path": str(model_path),
            "output_dir": str(output_dir),
            "final_train_loss": final_loss,
            "best_miou": best_miou,
        }
