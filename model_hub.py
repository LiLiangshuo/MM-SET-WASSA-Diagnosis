# -*- coding: utf-8 -*-
"""智能模型权重加载器：本地 checkpoints/ -> Hugging Face Hub -> GitHub Releases 自动回退。"""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

BASE_DIR = Path(__file__).resolve().parent
LOCAL_CKPT_DIR = BASE_DIR / "checkpoints"

SUPPORTED_DATASETS = ("HIT", "CWRU", "HUB", "Simulation")


def get_checkpoint_path(dataset_name: str) -> Path:
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"仅支持部署数据集 {SUPPORTED_DATASETS}，收到: {dataset_name}")
    fname = f"mm_set_wassa_{dataset_name}_best_fold.pt"
    local_p = LOCAL_CKPT_DIR / fname
    if local_p.is_file() and local_p.stat().st_size > 1_000_000:
        return local_p

    # 1. 若配置了 HF_MODEL_REPO 环境变量，自动从 Hugging Face Hub 拉取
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

    # 2. 若配置了 GITHUB_RELEASE_BASE 环境变量（如 https://github.com/<user>/<repo>/releases/download/v1.0），自动拉取
    gh_base = os.environ.get("GITHUB_RELEASE_BASE", "").strip().rstrip("/")
    if gh_base:
        LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        url = f"{gh_base}/{fname}"
        tmp = local_p.with_suffix(".pt.part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(local_p)
        return local_p

    raise FileNotFoundError(
        f"未找到模型权重 {local_p}。请将 4 套 .pt 权重置于 checkpoints/ 目录，"
        f"或设置环境变量 HF_MODEL_REPO / GITHUB_RELEASE_BASE 自动下载。"
    )
