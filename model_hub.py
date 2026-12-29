# -*- coding: utf-8 -*-
"""Checkpoint resolver: local checkpoints/ -> Hugging Face Hub -> GitHub Releases fallback."""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
LOCAL_CKPT_DIR = BASE_DIR / "checkpoints"

SUPPORTED_DATASETS = ("CWRU", "HUB", "SDUST", "Simulation")


def get_checkpoint_path(dataset_name: str) -> Path:
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Only datasets {SUPPORTED_DATASETS} are supported; received: {dataset_name}")
    fname = f"mm_set_wassa_{dataset_name}_best_fold.pt"
    local_p = LOCAL_CKPT_DIR / fname
    if local_p.is_file() and local_p.stat().st_size > 1_000_000:
        return local_p

    hf_repo = os.environ.get("HF_MODEL_REPO", "").strip()
    if hf_repo:
        from huggingface_hub import hf_hub_download
        LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download(
            repo_id=hf_repo,
            filename=f"checkpoints/{fname}",
            repo_type=os.environ.get("HF_MODEL_REPO_TYPE", "model"),
            local_dir=str(BASE_DIR),
        )
        return Path(dl)

    gh_base = os.environ.get("GITHUB_RELEASE_BASE", "").strip().rstrip("/")
    if gh_base:
        LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        url = f"{gh_base}/{fname}"
        tmp = local_p.with_suffix(".pt.part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(local_p)
        return local_p

    raise FileNotFoundError(
        f"Checkpoint not found at {local_p}. Place the 4 .pt checkpoints under checkpoints/ "
        f"or configure HF_MODEL_REPO / GITHUB_RELEASE_BASE."
    )
