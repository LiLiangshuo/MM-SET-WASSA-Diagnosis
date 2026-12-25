# -*- coding: utf-8 -*-
"""通用振动数据文件读取器（.npy/.npz/.csv/.txt/.mat）与实时 SET 时频诊断图生成器。"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def load_vibration_file(file_path: str | Path, *, dataset_hint: str = "CWRU") -> tuple[np.ndarray, list[bool], str]:
    """
    通用读取用户上传的振动信号文件：
      - .npy / .npz : 支持 1D (N,) 或 2D (C, N) / (N, C)
      - .csv / .txt : 自动兼容逗号/制表符/空白分隔并跳过文本表头
      - .mat        : 优先兼容 CWRU (BA/DE/FE) 与常见结构字段，回退取最大数值矩阵
    返回: (arr[C, N] float64, valid_channels, load_note)
    """
    p = Path(file_path)
    suf = p.suffix.lower()
    note = ""

    if suf == ".npy":
        raw = np.load(p, allow_pickle=False)
        note = f"NPY 数组 shape={tuple(raw.shape)}"
    elif suf == ".npz":
        z = np.load(p, allow_pickle=False)
        arrs = [np.asarray(z[k]) for k in z.files if np.issubdtype(np.asarray(z[k]).dtype, np.number) and np.asarray(z[k]).size >= 256]
        if not arrs:
            raise ValueError("NPZ 文件中未找到有效振动数值数组（长度需 >= 256）。")
        raw = max(arrs, key=lambda a: a.size)
        note = f"NPZ 数组 shape={tuple(raw.shape)}"
    elif suf in (".csv", ".txt"):
        rows = []
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                parts = re.split(r"[,\t;\s]+", s)
                try:
                    vals = [float(x) for x in parts if x != ""]
                except ValueError:
                    continue
                if vals:
                    rows.append(vals)
        if not rows:
            raise ValueError("CSV/TXT 文件中未解析到有效数值行。")
        min_cols = min(len(r) for r in rows)
        raw = np.asarray([r[:min_cols] for r in rows], dtype=np.float64)
        note = f"文本表格 ({raw.shape[0]} 行 × {raw.shape[1]} 列)"
    elif suf == ".mat":
        d = loadmat(str(p), simplify_cells=True)
        cwru_map: dict[str, np.ndarray] = {}
        for k, v in d.items():
            m = re.fullmatch(r"X\d+_(BA|DE|FE)_time", k, re.I)
            if m:
                cwru_map[m[1].upper()] = np.asarray(v, dtype=np.float64).reshape(-1)
        if cwru_map:
            order = ("BA", "DE", "FE")
            max_l = min(len(v) for v in cwru_map.values())
            ch_arrs = []
            valid = []
            for ch in order:
                if ch in cwru_map:
                    ch_arrs.append(cwru_map[ch][:max_l])
                    valid.append(True)
                else:
                    ch_arrs.append(np.zeros(max_l, dtype=np.float64))
                    valid.append(False)
            arr = np.stack(ch_arrs, axis=0)
            return arr, valid, f"MAT CWRU 通道 {list(cwru_map.keys())}, 长度={max_l}"

        cands = [
            np.asarray(v, dtype=np.float64)
            for k, v in d.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
            and np.issubdtype(v.dtype, np.number) and v.size >= 256
        ]
        if not cands:
            raise ValueError("MAT 文件中未找到长度 >= 256 的数值振动矩阵。")
        raw = max(cands, key=lambda a: a.size)
        note = f"MAT 数值数组 shape={tuple(raw.shape)}"
    else:
        raise ValueError(f"暂不支持的文件格式 `{suf}`，请上传 .npy / .npz / .csv / .txt / .mat 文件。")

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2:
        # 若行数远大于列数且列数 <= 12，视为 (N, C) 转置为 (C, N)
        if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 12:
            arr = arr.T
    else:
        arr = arr.reshape(-1)[None, :]

    if arr.shape[1] < 256:
        raise ValueError(f"信号采样点数过短（当前仅 {arr.shape[1]} 点，要求至少 256 点）。")

    # 限制最多 6 通道，并自动剔除全零空通道
    arr = arr[:6].copy()
    valid = [bool(np.isfinite(arr[i]).any() and np.nanstd(arr[i]) > 1e-12) for i in range(arr.shape[0])]
    if not any(valid):
        valid[0] = True
    return arr, valid, note


def render_live_signal_analysis_figure(
    wave_arr: np.ndarray,
    valid_channels: list[bool],
    fs: int,
    mm_module: Any,
    title_prefix: str = "",
):
    """为用户上传的振动信号生成三联高清物理诊断图：时域波形 + FFT 幅值谱 + SET 同步提取时频图。"""
    plt.rcParams["font.sans-serif"] = [
        "SimSun", "Microsoft YaHei", "Noto Sans CJK SC", "Noto Serif CJK SC",
        "WenQuanYi Zen Hei", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    ch_idx = next((i for i, ok in enumerate(valid_channels) if ok), 0)
    x_raw = mm_module._fill_nonfinite(wave_arr[ch_idx])
    win_pts = min(len(x_raw), int(round(fs * 1.0)))
    x = x_raw[:win_pts]
    t = np.arange(len(x)) / float(fs)
    xn = (x - x.mean()) / max(float(x.std()), 1e-12)

    # FFT 单边幅值谱
    taper = np.hanning(len(xn))
    freqs = np.fft.rfftfreq(len(xn), d=1.0 / float(fs))
    amp = 2.0 * np.abs(np.fft.rfft(xn * taper)) / max(float(taper.sum()), 1e-12)

    # SET 同步提取时频图（取 64 个时间点以保证秒级响应）
    positions = np.linspace(0, len(xn) - 1, min(len(xn), 64), dtype=int)
    t_set = positions / float(fs)
    _, extracted, _, _ = mm_module.set_y(xn, positions=positions, amp_threshold=0.8)
    set_mag = np.abs(extracted)
    hz_set = np.arange(set_mag.shape[0]) * (float(fs) / float(len(xn)))

    # 将高频段折叠至 96 行以便网页高清渲染
    n_bins = min(96, set_mag.shape[0])
    edges = np.linspace(0, set_mag.shape[0], n_bins + 1, dtype=int)
    grid = np.stack([
        set_mag[l:r].max(axis=0) if r > l else np.zeros(set_mag.shape[1])
        for l, r in zip(edges[:-1], edges[1:])
    ])
    hz_grid = np.linspace(0.0, float(fs) / 2.0, n_bins)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=160, gridspec_kw={"wspace": 0.28})

    # (a) 时域波形
    ax0 = axes[0]
    ax0.plot(t, x, color="#2563EB", lw=0.65)
    ax0.set_title(f"(a) 时域振动波形 (Ch {ch_idx})", fontsize=10.0, fontweight="bold")
    ax0.set_xlabel("Time / s", fontsize=8.8)
    ax0.set_ylabel("Amplitude", fontsize=8.8)
    ax0.grid(True, ls="--", lw=0.45, color="#CBD5E1")
    ax0.tick_params(labelsize=8.0)

    # (b) FFT 单边幅值谱
    ax1 = axes[1]
    ax1.plot(freqs, amp, color="#DC2626", lw=0.8)
    pk_i = int(np.argmax(amp[1:]) + 1) if len(amp) > 2 else 0
    ax1.axvline(freqs[pk_i], color="#1E293B", ls="--", lw=0.8, alpha=0.7)
    ax1.set_title(f"(b) 单边 FFT 谱 (主峰 {freqs[pk_i]:.1f} Hz)", fontsize=10.0, fontweight="bold")
    ax1.set_xlabel("Frequency / Hz", fontsize=8.8)
    ax1.set_ylabel("Amplitude", fontsize=8.8)
    ax1.set_xlim(0, float(fs) / 2.0)
    ax1.grid(True, ls="--", lw=0.45, color="#CBD5E1")
    ax1.tick_params(labelsize=8.0)

    # (c) SET 同步提取时频图
    ax2 = axes[2]
    vmax = float(np.percentile(grid[grid > 0], 99.2)) if np.any(grid > 0) else 1.0
    ax2.pcolormesh(t_set, hz_grid, grid, cmap="jet", shading="auto", vmin=0.0, vmax=max(vmax, 1e-12))
    ax2.set_title("(c) SET 同步提取时频脊线图", fontsize=10.0, fontweight="bold")
    ax2.set_xlabel("Time / s", fontsize=8.8)
    ax2.set_ylabel("Frequency / Hz", fontsize=8.8)
    ax2.tick_params(labelsize=8.0)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11.0, fontweight="bold", y=0.965)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.81, bottom=0.16)
    return fig
