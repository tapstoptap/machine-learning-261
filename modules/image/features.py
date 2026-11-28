"""Pretrained CNN feature extraction and .npy persistence for Task 3 (Image)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from modules.common.download import download
from modules.common.features import FEATURE_DIR, feature_path, load_features, save_features
from modules.image.data import get_splits

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MANIFEST_PATH = FEATURE_DIR / "image" / "manifest.json"


class _PathImageDataset(Dataset):
    """Lightweight map-style dataset decoding RGB images on the fly."""

    def __init__(self, paths: Sequence[str], transform: transforms.Compose):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def build_image_transform(cfg: dict) -> transforms.Compose:
    """Build deterministic resize + tensor + optional ImageNet normalization."""
    fcfg = cfg.get("feature") or {}
    resize = int(fcfg.get("resize", 224))
    normalize = fcfg.get("normalize", "imagenet")

    steps: list = [
        transforms.Resize(
            (resize, resize),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.ToTensor(),
    ]
    if normalize == "imagenet":
        steps.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalize in {None, "none"}:
        pass
    else:
        raise ValueError(f"Unsupported feature.normalize={normalize!r}; expected 'imagenet' or 'none'.")
    return transforms.Compose(steps)


def load_backbone(backbone: str, device: torch.device) -> tuple[nn.Module, int]:
    """Load a frozen ImageNet-pretrained CNN trunk returning penultimate embeddings."""
    if backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()
        dim = 2048
    elif backbone == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()
        dim = 1280
    else:
        raise ValueError(
            f"Unsupported backbone {backbone!r} in Minimum Pass. "
            "Supported: 'resnet50', 'efficientnet_b0'."
        )
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net.to(device), dim


def select_device(cfg: dict) -> torch.device:
    requested = (cfg.get("feature") or {}).get("device")
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_backbone_arrays(paths: Sequence[str], cfg: dict) -> tuple[np.ndarray, float]:
    """Run batched frozen forward passes and return (N, D) float32 embeddings + elapsed seconds."""
    fcfg = cfg.get("feature") or {}
    backbone = fcfg.get("backbone", "resnet50")
    batch_size = int(fcfg.get("batch_size", 256))
    default_workers = 0 if os.name == "nt" else 2
    num_workers = int(fcfg.get("num_workers", default_workers))

    device = select_device(cfg)
    transform = build_image_transform(cfg)
    dataset = _PathImageDataset(paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model, expected_dim = load_backbone(backbone, device)
    chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    start = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=use_amp)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                feats = model(batch)
            chunks.append(feats.float().cpu().numpy())
    elapsed = time.perf_counter() - start

    output = np.concatenate(chunks, axis=0).astype(np.float32, copy=False) if chunks else np.empty((0, expected_dim), dtype=np.float32)
    if output.shape != (len(paths), expected_dim):
        raise RuntimeError(f"Expected embedding shape {(len(paths), expected_dim)}, got {output.shape}")
    return output, elapsed


def feature_stem(cfg: dict, split_name: str) -> str:
    """Build a deterministic cache key encoding all embedding-affecting config options."""
    fcfg = cfg.get("feature") or {}
    backbone = fcfg.get("backbone", "resnet50")
    resize = int(fcfg.get("resize", 224))
    norm = fcfg.get("normalize") or "none"
    seed = int(cfg.get("seed", 42))

    parts = [backbone, f"r{resize}", str(norm)]
    if seed != 42:
        parts.append(f"s{seed}")
    if split_name == "train" and cfg.get("subsample") is not None:
        parts.append(f"sub{int(cfg['subsample'])}")
    if split_name == "test" and (cfg.get("data") or {}).get("test_subsample") is not None:
        parts.append(f"tsub{int(cfg['data']['test_subsample'])}")
    parts.append(split_name)
    return "_".join(parts)


def _hash_rel_paths(rel_paths: Sequence[str]) -> str:
    joined = "\n".join(rel_paths).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:16]


def _read_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"task": "image", "dataset": "EuroSAT_RGB", "files": {}}


def _update_manifest(entry_key: str, metadata: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest()
    manifest.setdefault("files", {})[entry_key] = metadata
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def ensure_split_features(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached train/test .npy embeddings (or extract & save them) with strict alignment checks."""
    train_df, test_df = get_splits(cfg)
    release_urls = (cfg.get("feature") or {}).get("release_urls") or {}
    manifest = _read_manifest().get("files", {})

    arrays: dict[str, np.ndarray] = {}
    for split_name, split_df in (("train", train_df), ("test", test_df)):
        stem = feature_stem(cfg, split_name)
        npy_path = feature_path("image", stem)
        expected_hash = _hash_rel_paths(split_df["rel_path"].tolist())

        if not npy_path.exists() and stem in release_urls:
            download(release_urls[stem], npy_path.name, dest_dir=npy_path.parent, timeout=300)

        cached_meta = manifest.get(f"{stem}.npy")
        needs_extract = not npy_path.exists()
        if not needs_extract and cached_meta and cached_meta.get("rel_paths_sha256") != expected_hash:
            needs_extract = True

        if needs_extract:
            feats, elapsed = extract_backbone_arrays(split_df["path"].tolist(), cfg)
            save_features("image", stem, feats)
            _update_manifest(
                f"{stem}.npy",
                {
                    "split": split_name,
                    "backbone": (cfg.get("feature") or {}).get("backbone", "resnet50"),
                    "resize": int((cfg.get("feature") or {}).get("resize", 224)),
                    "normalize": (cfg.get("feature") or {}).get("normalize", "imagenet"),
                    "shape": list(feats.shape),
                    "dtype": str(feats.dtype),
                    "bytes": int(npy_path.stat().st_size),
                    "rel_paths_sha256": expected_hash,
                    "extraction_time_s": round(elapsed, 3),
                    "device": str(select_device(cfg)),
                },
            )
            arrays[split_name] = feats
        else:
            loaded = load_features("image", stem)
            if loaded.shape[0] != len(split_df):
                raise ValueError(
                    f"Cached feature file {npy_path} has {loaded.shape[0]} rows, "
                    f"expected {len(split_df)} for current split."
                )
            arrays[split_name] = loaded.astype(np.float32, copy=False)

    y_train = train_df["label"].to_numpy(dtype="<U24")
    y_test = test_df["label"].to_numpy(dtype="<U24")
    return arrays["train"], arrays["test"], y_train, y_test
