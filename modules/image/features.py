"""Pretrained CNN/ViT and classical HOG feature extraction + .npy persistence for Task 3."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from modules.common.download import download
from modules.common.features import FEATURE_DIR, feature_path, load_features, save_features
from modules.image.data import get_splits

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MANIFEST_PATH = FEATURE_DIR / "image" / "manifest.json"
_RELEASE_BASE = "https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1"
DEFAULT_RELEASE_URLS = {
    stem: f"{_RELEASE_BASE}/{stem}.npy"
    for stem in (
        "resnet50_r224_imagenet_train",
        "resnet50_r224_imagenet_test",
        "efficientnet_b0_r224_imagenet_train",
        "efficientnet_b0_r224_imagenet_test",
        "efficientnet_b0_r128_imagenet_train",
        "efficientnet_b0_r128_imagenet_test",
        "efficientnet_b0_r64_imagenet_train",
        "efficientnet_b0_r64_imagenet_test",
        "vit_b_16_r224_imagenet_train",
        "vit_b_16_r224_imagenet_test",
        "hog_r64_none_train",
        "hog_r64_none_test",
    )
}

_ARRAY_MEM_CACHE: dict[tuple[str, str], np.ndarray] = {}


class _CompactRGBDataset(Dataset):
    """Decode compact uint8 RGB tensors on CPU; resize & normalize happen on GPU/batch."""

    def __init__(self, paths: Sequence[str], fallback_size: tuple[int, int] = (64, 64)):
        self.paths = list(paths)
        self.fallback_size = fallback_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
            if rgb.size != self.fallback_size:
                rgb = rgb.resize(self.fallback_size, Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8).copy()
        return torch.from_numpy(arr)


def load_backbone(backbone: str, device: torch.device, resize: int = 224) -> tuple[nn.Module, int]:
    """Load a frozen ImageNet-pretrained CNN or Vision Transformer trunk."""
    if backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()
        dim = 2048
    elif backbone == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()
        dim = 1280
    elif backbone == "vit_b_16":
        if resize != 224:
            raise ValueError(f"vit_b_16 requires feature.resize=224 (got {resize}).")
        net = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        net.heads = nn.Identity()
        dim = 768
    else:
        raise ValueError(
            f"Unsupported backbone {backbone!r}. "
            "Supported: 'resnet50', 'efficientnet_b0', 'vit_b_16', 'hog'."
        )
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net.to(device), dim


def _compute_hog_batch(
    x_rgb: torch.Tensor,
    cell_size: int = 8,
    nbins: int = 9,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Vectorized Dalal-Triggs HOG (unsigned 0..pi gradients, 8x8 cells, 2x2 L2-Hys blocks)."""
    # x_rgb: (B, 3, H, W) in [0, 1]
    gray = 0.2989 * x_rgb[:, 0] + 0.5870 * x_rgb[:, 1] + 0.1140 * x_rgb[:, 2]
    bsz, height, width = gray.shape
    if height % cell_size != 0 or width % cell_size != 0:
        raise ValueError(f"HOG image size {(height, width)} must be divisible by cell_size={cell_size}.")

    padded = F.pad(gray.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    gx = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
    gy = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]

    mag = torch.hypot(gx, gy)
    angle = torch.remainder(torch.atan2(gy, gx), math.pi)
    bin_coord = angle * (nbins / math.pi)
    b0 = torch.floor(bin_coord).to(torch.long) % nbins
    b1 = (b0 + 1) % nbins
    w1 = bin_coord - torch.floor(bin_coord)
    w0 = 1.0 - w1

    ncy, ncx = height // cell_size, width // cell_size
    mag_cells = mag.view(bsz, ncy, cell_size, ncx, cell_size).permute(0, 1, 3, 2, 4).reshape(bsz, ncy, ncx, -1)
    b0_cells = b0.view(bsz, ncy, cell_size, ncx, cell_size).permute(0, 1, 3, 2, 4).reshape(bsz, ncy, ncx, -1)
    b1_cells = b1.view(bsz, ncy, cell_size, ncx, cell_size).permute(0, 1, 3, 2, 4).reshape(bsz, ncy, ncx, -1)
    w0_cells = w0.view(bsz, ncy, cell_size, ncx, cell_size).permute(0, 1, 3, 2, 4).reshape(bsz, ncy, ncx, -1)
    w1_cells = w1.view(bsz, ncy, cell_size, ncx, cell_size).permute(0, 1, 3, 2, 4).reshape(bsz, ncy, ncx, -1)

    cell_hist = torch.zeros((bsz, ncy, ncx, nbins), device=x_rgb.device, dtype=torch.float32)
    cell_hist.scatter_add_(3, b0_cells, mag_cells * w0_cells)
    cell_hist.scatter_add_(3, b1_cells, mag_cells * w1_cells)

    blocks = torch.cat(
        [
            cell_hist[:, :-1, :-1, :],
            cell_hist[:, :-1, 1:, :],
            cell_hist[:, 1:, :-1, :],
            cell_hist[:, 1:, 1:, :],
        ],
        dim=-1,
    )
    blocks = blocks / torch.sqrt(blocks.square().sum(dim=-1, keepdim=True) + eps * eps)
    blocks = torch.clamp(blocks, max=0.2)
    blocks = blocks / torch.sqrt(blocks.square().sum(dim=-1, keepdim=True) + eps * eps)
    return blocks.reshape(bsz, -1)


def select_device(cfg: dict) -> torch.device:
    requested = (cfg.get("feature") or {}).get("device")
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_backbone_arrays(paths: Sequence[str], cfg: dict) -> tuple[np.ndarray, float]:
    """Run batched feature extraction (frozen CNN/ViT or vectorized HOG) with progress logging."""
    fcfg = cfg.get("feature") or {}
    backbone = fcfg.get("backbone", "resnet50")
    default_resize = 64 if backbone == "hog" else 224
    resize = int(fcfg.get("resize", default_resize))
    normalize = "none" if backbone == "hog" else fcfg.get("normalize", "imagenet")
    if normalize not in {"imagenet", "none", None}:
        raise ValueError(f"Unsupported feature.normalize={normalize!r}; expected 'imagenet' or 'none'.")

    device = select_device(cfg)
    use_amp = device.type == "cuda" and backbone != "hog"
    default_bs = 256 if backbone == "vit_b_16" else (512 if device.type == "cuda" else 128)
    batch_size = int(fcfg.get("batch_size", default_bs))
    if backbone == "vit_b_16":
        batch_size = min(batch_size, 256)
    default_workers = 0 if os.name == "nt" else 2
    num_workers = int(fcfg.get("num_workers", default_workers))

    dataset = _CompactRGBDataset(paths)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(dataset, **loader_kwargs)

    if backbone == "hog":
        model = None
        expected_dim = ((resize // 8) - 1) * ((resize // 8) - 1) * 36
    else:
        model, expected_dim = load_backbone(backbone, device, resize=resize)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    chunks: list[np.ndarray] = []
    n_total = len(paths)
    n_batches = max(len(loader), 1)
    log_step = max(n_batches // 4, 1)
    seen_imgs = 0

    start = time.perf_counter()
    with torch.inference_mode():
        for b_idx, batch_u8 in enumerate(loader, start=1):
            x = batch_u8.to(device, non_blocking=(device.type == "cuda")).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
            if x.shape[-2] != resize or x.shape[-1] != resize:
                x = F.interpolate(x, size=(resize, resize), mode="bilinear", align_corners=False, antialias=True)
            if backbone == "hog":
                feats = _compute_hog_batch(x)
            else:
                if normalize == "imagenet":
                    x = (x - mean_t) / std_t
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    feats = model(x)
            chunks.append(feats.float().cpu().numpy())
            seen_imgs += int(batch_u8.shape[0])
            if b_idx == 1 or b_idx % log_step == 0 or b_idx == n_batches:
                dt = max(time.perf_counter() - start, 1e-6)
                print(
                    f"  [{backbone} r{resize} | {device.type}] {seen_imgs:,}/{n_total:,} images "
                    f"({100.0 * seen_imgs / max(n_total, 1):.0f}%) — {seen_imgs / dt:.0f} img/s"
                )
    elapsed = time.perf_counter() - start

    output = (
        np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        if chunks
        else np.empty((0, expected_dim), dtype=np.float32)
    )
    if output.shape != (n_total, expected_dim):
        raise RuntimeError(f"Expected embedding shape {(n_total, expected_dim)}, got {output.shape}")
    return output, elapsed


def feature_stem(cfg: dict, split_name: str) -> str:
    """Build a deterministic cache key encoding all embedding-affecting config options."""
    fcfg = cfg.get("feature") or {}
    backbone = fcfg.get("backbone", "resnet50")
    default_resize = 64 if backbone == "hog" else 224
    resize = int(fcfg.get("resize", default_resize))
    norm = "none" if backbone == "hog" else (fcfg.get("normalize") or "none")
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
    fcfg = cfg.get("feature") or {}
    backbone = fcfg.get("backbone", "resnet50")
    default_resize = 64 if backbone == "hog" else 224
    resize = int(fcfg.get("resize", default_resize))
    norm = "none" if backbone == "hog" else fcfg.get("normalize", "imagenet")

    release_urls = {**DEFAULT_RELEASE_URLS, **(fcfg.get("release_urls") or {})}
    use_cache_mode = fcfg.get("use_release_cache", "auto")
    device = select_device(cfg)
    allow_release_download = (
        use_cache_mode is True
        or (use_cache_mode == "auto" and device.type == "cpu")
    )
    manifest = _read_manifest().get("files", {})

    arrays: dict[str, np.ndarray] = {}
    for split_name, split_df in (("train", train_df), ("test", test_df)):
        stem = feature_stem(cfg, split_name)
        npy_path = feature_path("image", stem)
        expected_hash = _hash_rel_paths(split_df["rel_path"].tolist())
        mem_key = (stem, expected_hash)

        if mem_key in _ARRAY_MEM_CACHE and npy_path.exists():
            arrays[split_name] = _ARRAY_MEM_CACHE[mem_key]
            continue

        if not npy_path.exists() and allow_release_download and stem in release_urls:
            print(f"  [release-cache] Downloading {npy_path.name} from GitHub Release ...", flush=True)
            download(release_urls[stem], npy_path.name, dest_dir=npy_path.parent, timeout=300)
            if f"{stem}.npy" not in manifest:
                arr_tmp = load_features("image", stem)
                _update_manifest(
                    f"{stem}.npy",
                    {
                        "split": split_name,
                        "backbone": backbone,
                        "resize": resize,
                        "normalize": norm,
                        "shape": list(arr_tmp.shape),
                        "dtype": str(arr_tmp.dtype),
                        "bytes": int(npy_path.stat().st_size),
                        "rel_paths_sha256": expected_hash,
                        "source": "github_release_t3-features-v1",
                    },
                )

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
                    "backbone": backbone,
                    "resize": resize,
                    "normalize": norm,
                    "shape": list(feats.shape),
                    "dtype": str(feats.dtype),
                    "bytes": int(npy_path.stat().st_size),
                    "rel_paths_sha256": expected_hash,
                    "extraction_time_s": round(elapsed, 3),
                    "device": str(select_device(cfg)),
                },
            )
            _ARRAY_MEM_CACHE[mem_key] = feats
            arrays[split_name] = feats
        else:
            loaded = load_features("image", stem)
            if loaded.shape[0] != len(split_df):
                raise ValueError(
                    f"Cached feature file {npy_path} has {loaded.shape[0]} rows, "
                    f"expected {len(split_df)} for current split."
                )
            arr = loaded.astype(np.float32, copy=False)
            _ARRAY_MEM_CACHE[mem_key] = arr
            arrays[split_name] = arr

    y_train = train_df["label"].to_numpy(dtype="<U24")
    y_test = test_df["label"].to_numpy(dtype="<U24")
    return arrays["train"], arrays["test"], y_train, y_test
