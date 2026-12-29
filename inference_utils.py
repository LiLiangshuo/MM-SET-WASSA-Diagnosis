# -*- coding: utf-8 -*-
"""Universal vibration file loader (.npy/.npz/.csv/.txt/.mat) & compact English live SET plot renderer."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

UTILS_VERSION = "2.4.0-en-0p1s"


def load_vibration_file(file_path: str | Path, *, dataset_hint: str = "CWRU") -> tuple[np.ndarray, list[bool], str]:
    """
    Load user-uploaded vibration waveform files:
      - .npy / .npz : 1D (N,) or 2D (C, N) / (N, C)
      - .csv / .txt : auto-detect delimiter (comma/tab/space) and skip text headers
      - .mat        : supports CWRU (BA/DE/FE) keys or largest numeric matrix
    Returns: (arr[C, N] float64, valid_channels, load_note)
    """
    p = Path(file_path)
    suf = p.suffix.lower()
    note = ""

    if suf == ".npy":
        raw = np.load(p, allow_pickle=False)
        note = f"NPY array {tuple(raw.shape)}"
    elif suf == ".npz":
        z = np.load(p, allow_pickle=False)
        arrs = [
            np.asarray(z[k])
            for k in z.files
            if np.issubdtype(np.asarray(z[k]).dtype, np.number) and np.asarray(z[k]).size >= 64
        ]
        if not arrs:
            raise ValueError("No valid numeric vibration array (length >= 64) found in NPZ file.")
        raw = max(arrs, key=lambda a: a.size)
        note = f"NPZ array {tuple(raw.shape)}"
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
            raise ValueError("No valid numeric rows could be parsed from the CSV/TXT file.")
        min_cols = min(len(r) for r in rows)
        raw = np.asarray([r[:min_cols] for r in rows], dtype=np.float64)
        note = f"Delimited table ({raw.shape[0]}×{raw.shape[1]})"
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
            return arr, valid, f"MAT CWRU channels {list(cwru_map.keys())}, N={max_l}"

        cands = [
            np.asarray(v, dtype=np.float64)
            for k, v in d.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
            and np.issubdtype(v.dtype, np.number) and v.size >= 64
        ]
        if not cands:
            raise ValueError("No numeric vibration matrix (length >= 64) found in MAT file.")
        raw = max(cands, key=lambda a: a.size)
        note = f"MAT array {tuple(raw.shape)}"
    else:
        raise ValueError(f"Unsupported file format '{suf}'. Please upload .npy, .npz, .csv, .txt, or .mat.")

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2:
        if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 12:
            arr = arr.T
    else:
        arr = arr.reshape(-1)[None, :]

    if arr.shape[1] < 64:
        raise ValueError(f"Signal length too short ({arr.shape[1]} samples; minimum required is 64).")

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
    window_seconds: float = 0.1,
):
    """Render compact publication-grade 3-panel English diagnostic figure: Waveform | FFT | SET TFR."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.unicode_minus": False,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    ch_idx = next((i for i, ok in enumerate(valid_channels) if ok), 0)
    x_raw = mm_module._fill_nonfinite(wave_arr[ch_idx])
    win_pts = min(len(x_raw), max(64, int(round(fs * float(window_seconds)))))
    x = x_raw[:win_pts]
    t = np.arange(len(x)) / float(fs)
    xn = (x - x.mean()) / max(float(x.std()), 1e-12)

    taper = np.hanning(len(xn))
    freqs = np.fft.rfftfreq(len(xn), d=1.0 / float(fs))
    amp = 2.0 * np.abs(np.fft.rfft(xn * taper)) / max(float(taper.sum()), 1e-12)

    positions = np.linspace(0, len(xn) - 1, min(len(xn), 64), dtype=int)
    t_set = positions / float(fs)
    _, extracted, _, _ = mm_module.set_y(xn, positions=positions, amp_threshold=0.8)
    set_mag = np.abs(extracted)

    n_bins = min(96, set_mag.shape[0])
    edges = np.linspace(0, set_mag.shape[0], n_bins + 1, dtype=int)
    grid = np.stack([
        set_mag[l:r].max(axis=0) if r > l else np.zeros(set_mag.shape[1])
        for l, r in zip(edges[:-1], edges[1:])
    ])
    hz_grid = np.linspace(0.0, float(fs) / 2.0, n_bins)

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.95), dpi=180, gridspec_kw={"wspace": 0.29})

    # (a) Time-domain waveform
    ax0 = axes[0]
    ax0.plot(t, x, color="#2563EB", lw=0.68)
    ax0.set_title(f"(a) Waveform (Ch {ch_idx})", fontsize=10.4, fontweight="bold", pad=5)
    ax0.set_xlabel("Time (s)", fontsize=9.2, labelpad=2)
    ax0.set_ylabel("Amplitude", fontsize=9.2, labelpad=2)
    ax0.grid(True, ls="--", lw=0.45, color="#CBD5E1")
    ax0.tick_params(labelsize=8.4, top=True, right=True)

    # (b) FFT single-sided spectrum
    ax1 = axes[1]
    ax1.plot(freqs, amp, color="#DC2626", lw=0.82)
    pk_i = int(np.argmax(amp[1:]) + 1) if len(amp) > 2 else 0
    ax1.axvline(freqs[pk_i], color="#1E293B", ls="--", lw=0.82, alpha=0.75)
    ax1.set_title(f"(b) FFT Spectrum (Peak {freqs[pk_i]:.0f} Hz)", fontsize=10.4, fontweight="bold", pad=5)
    ax1.set_xlabel("Frequency (Hz)", fontsize=9.2, labelpad=2)
    ax1.set_ylabel("Magnitude", fontsize=9.2, labelpad=2)
    ax1.set_xlim(0, float(fs) / 2.0)
    ax1.grid(True, ls="--", lw=0.45, color="#CBD5E1")
    ax1.tick_params(labelsize=8.4, top=True, right=True)

    # (c) SET Time-Frequency Ridge Map
    ax2 = axes[2]
    vmax = float(np.percentile(grid[grid > 0], 99.2)) if np.any(grid > 0) else 1.0
    ax2.pcolormesh(t_set, hz_grid, grid, cmap="jet", shading="auto", vmin=0.0, vmax=max(vmax, 1e-12))
    ax2.set_title("(c) SET Ridge Map (TFR)", fontsize=10.4, fontweight="bold", pad=5)
    ax2.set_xlabel("Time (s)", fontsize=9.2, labelpad=2)
    ax2.set_ylabel("Frequency (Hz)", fontsize=9.2, labelpad=2)
    ax2.tick_params(labelsize=8.4, top=True, right=True)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11.0, fontweight="bold", y=0.985, color="#0F172A")
        fig.subplots_adjust(left=0.068, right=0.988, top=0.81, bottom=0.18)
    else:
        fig.subplots_adjust(left=0.068, right=0.988, top=0.88, bottom=0.18)
    return fig
