# -*- coding: utf-8 -*-
"""
================================================================================
MM-SET-WASSA 统一单文件完整实现（含五折交叉验证 / 多数据集自适应读取 / 可视化出图）
================================================================================
模型全称：MM-SET-WASSA (Multimodal Synchroextracting-Transform WASSA)
核心流程：
  1. 原始振动信号读取（只需修改顶部 DATASET_PATHS 即可一键切换 HIT / CWRU / HUB / 仿真 / SDUST / 自定义文件夹）
  2. 5 视图多模态物理特征前端（原生采样率标准化 -> 重采样至 12 kHz ->
     [视图0] Hilbert 包络统计 + [视图1] 192 频带 FFT 谱 + [视图2] 16 对数频带 SET +
     [视图3] 16 线性频带 SET + [视图4] 64x48 二维 SET 时频图 + 实测观测文本线索 <obs>）
  3. 多模态神经网络主干：
     - 2D 时频图卷积编码器 SetMapEncoder
     - 物理距离/谐波/边带注意力主干 BearingWASSA + 多视图融合 MultiViewWASSA
     - 余弦原型对齐 SignalAligner + 因果 Transformer 文本解码器 SignalTextDecoder
  4. 三阶段端到端训练 + 验证集选参的多块 RBF 核岭回归读出（绝不使用测试折标签选参）
  5. 每个数据集严格执行「记录级防泄漏五折交叉验证（5-Fold CV）」：
     - 同一采集记录的所有子段/滑窗绝不跨折拆分，彻底杜绝时间泄漏
     - 输出每折明细、五折 Mean ± Std、全量折外（OOF）混淆矩阵、t-SNE/PCA 及箱线图

运行示例：
  python mm_set_wassa_unified.py
  python mm_set_wassa_unified.py --datasets HIT CWRU HUB
  python mm_set_wassa_unified.py --datasets SDUST --folds 5 --enc-epochs 30
================================================================================
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from typing import Any
import uuid

try:
    import h5py
except ImportError:
    h5py = None
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from scipy import signal
from scipy.fft import rfft
from scipy.io import loadmat
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F


# ==============================================================================
# ★★★ 一、全局超参数与文件路径集中配置区（只需修改此处即可调参与换数据集） ★★★
# ==============================================================================
CONFIG: dict[str, Any] = {
    # ---------- 1. 数据集路径与启停选择（换路径即可直接运行） ----------
    # 说明：
    #   - augmented_folder : 指向由 augment_bearing_datasets.py 生成的增强数据集目录（含 metadata.json 与 类别/*.npy），
    #                        自动读取 record_id 执行严格防泄漏分组五折交叉验证（StratifiedGroupKFold），
    #                        同一原始记录切分/增强的全部样本绝不跨 Train/Val/Test 泄漏！
    #   - 若需切回原始数据集（D:\轴承\原始数据集轴承数据集），只需把各 path 与 type 改回 hit/cwru/hub/simulation_h5/sdust/ottawa/upatras
    "DATASET_REGISTRY": {
        "CWRU": {
            "path": r"D:\轴承\增强轴承数据集_0p1s\CWRU",
            "type": "augmented_folder",
        },
        "HUB": {
            "path": r"D:\轴承\增强轴承数据集_0p1s\HUB",
            "type": "augmented_folder",
        },
        "SDUST": {
            "path": r"D:\轴承\增强轴承数据集_0p1s\SDUST",
            "type": "augmented_folder",
        },
        "Simulation": {
            "path": r"D:\轴承\增强轴承数据集_0p1s\Simulation",
            "type": "augmented_folder",
        },
        "Ottawa": {
            "path": r"D:\轴承\原始数据集轴承数据集\Ottawa-HuanHuang时变转速条件下采集的轴承振动数据",
            "type": "ottawa",
        },
        "UPATRAS": {
            "path": r"D:\轴承\原始数据集轴承数据集\UPATRAS_rotating_machinery_dataset",
            "type": "upatras",
        },
    },
    # Active 4 main datasets (0.1 s window)
    "ACTIVE_DATASETS": ["CWRU", "HUB", "SDUST", "Simulation"],

    # ---------- 2. 五折交叉验证与防泄漏配置 ----------
    "N_FOLDS": 5,                       # 交叉验证折数（固定五折交叉验证）
    "VAL_RATIO_IN_DEV": 0.18,           # 在每折 4/5 开发集中划出作为早停与核选参的验证集比例
    "SEED": 67,                         # 全局随机种子（保证结果可复现）
    "SPLIT_SPARSE_LONG_RECORDS": True,  # 若某类别独立记录数 < N_FOLDS（如 CWRU 健康仅 4 条 40s 长波形），
                                        # 自动将最长记录按中点切分为无重叠独立时段（间隔 2s 保护带），保证每折均含全部类别

    # ---------- 3. 信号预处理与 SET 多模态前端参数 ----------
    "TARGET_SAMPLE_RATE": 12000,        # 统一重采样基准频率 (Hz)
    "WINDOW_SECONDS": 0.1,              # 单窗口时长 (s) — 0.1 s 最新主实验口径
    "MAX_WINDOWS_PER_RECORD": 8,        # 每条采集记录最多抽取的均匀无重叠窗口数（越大越平滑，8~12 均可）
    "SET_TIME_SAMPLES": 48,             # 每窗口 SET 采样时间点数（决定二维时频图宽度）
    "SET_MAP_SHAPE": (64, 48),          # 二维 SET 时频图尺寸 (频率分箱数, 时间点数)
    "SET_AMP_THRESHOLD": 0.8,           # SET_Y 同步提取幅值门限系数（0.8 * mean(|x|)）
    "NUM_WORKERS": 12,                  # 多线程预处理工作线程数
    "USE_FEATURE_CACHE": True,          # 是否缓存预处理后的 SET 特征到磁盘（调模型超参时二次运行秒级加载）

    # ---------- 4. MM-SET-WASSA 模型结构超参数 ----------
    "MAX_CHANNELS": 6,                  # 统一最大传感器通道槽位数（兼容 1~6 通道数据集）
    "WASSA_VARIANT": "physics",         # 注意力变体: "physics" | "distance" | "vanilla" | "harmonic" | "sideband"
    "WASSA_WIDTH": 48,                  # WASSA 隐层 token 维度
    "WASSA_HEADS": 4,                   # WASSA 多头注意力头数
    "WASSA_DEPTH": 2,                   # WASSA 编码器层数
    "FUSION_DIM": 128,                  # 单通道多视图融合后特征维度
    "DROPOUT": 0.30,                    # 编码器与分类头 Dropout 比例
    "USE_TFR_IMAGE": True,              # 是否启用 2D SET 时频图分支 SetMapEncoder（False 即为无图消融版）
    "USE_OBS_PROMPT": True,             # 是否在文本提示词中注入实测观测证据 <obs>
    "USE_PROTO_PROJ": True,             # 是否在 SignalAligner 中启用可学习文本原型线性投影
    "DECODER_WIDTH": 96,                # 因果文本解码器宽度
    "DECODER_PREFIX": 4,                # 信号前缀嵌入长度
    "DECODER_HEADS": 4,                 # 解码器注意力头数
    "DECODER_LAYERS": 2,                # 解码器 Transformer 层数
    "DECODER_DROPOUT": 0.08,            # 解码器内部 Dropout

    # ---------- 5. 三阶段端到端训练超参数 ----------
    "BATCH_SIZE": 16,                   # 编码器与联合微调批大小
    "DEC_BATCH_SIZE": 64,               # 文本解码器训练批大小
    "ENC_MAX_EPOCHS": 40,               # 阶段一：编码器最大训练轮数
    "ENC_LR": 3e-4,                     # 阶段一：编码器 AdamW 学习率
    "ENC_WEIGHT_DECAY": 0.05,           # 阶段一：编码器权重衰减
    "ENC_PATIENCE": 7,                  # 阶段一：验证集早停耐心轮数
    "DEC_MAX_EPOCHS": 24,               # 阶段二：原型对齐解码器最大轮数
    "DEC_LR": 1e-3,                     # 阶段二：解码器学习率
    "DEC_WEIGHT_DECAY": 0.01,           # 阶段二：解码器权重衰减
    "DEC_PATIENCE": 5,                  # 阶段二：解码器早停耐心轮数
    "JOINT_EPOCHS": 8,                  # 阶段三：端到端多模态联合微调轮数（设 0 可关闭）
    "JOINT_ENC_LR": 5e-5,               # 阶段三：编码器微调学习率
    "JOINT_DEC_LR": 2e-4,               # 阶段三：解码器微调学习率
    "GRAD_CLIP": 2.0,                   # 梯度裁剪阈值

    # ---------- 6. 开发集内部 Group-CV 选参的多块物理 RBF 核读出超参数 ----------
    "USE_IMPULSE_DEMOD": True,          # 核读出中是否启用通用「多频带高阶冲击峭度/脉冲/裕度 + 6 频段包络调制谱」物理块
    "USE_RAW_AMPLITUDE": True,          # 核读出中是否纳入物理幅值统计块（对区分故障严重度与跨转速极有效）
    "KERNEL_INNER_FOLDS": 8,            # 开发集内部用于稳健选核超参的分组交叉验证折数（小工况集自动近留一工况选参）
    # 权重四元组对应: (192 频带 FFT 谱, SET 多尺度+2D时频图, 多频带高阶冲击统计, 物理幅值统计)
    "KERNEL_WEIGHT_GRID": [
        (1.0, 2.0, 2.0, 1.0),
        (1.0, 4.0, 1.0, 0.5),
        (0.5, 2.0, 2.0, 2.0),
        (0.0, 1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0, 2.0),
        (0.0, 1.0, 1.0, 4.0),
        (0.0, 1.0, 2.0, 4.0),
        (0.0, 2.0, 1.0, 4.0),
        (0.5, 1.0, 2.0, 4.0),
    ],
    "KERNEL_GAMMA_GRID": [0.1, 0.25, 0.5],
    "KERNEL_RIDGE_GRID": [0.01, 0.03],
    "KERNEL_FUSION_GRID": [
        ("linear", 0.65), ("linear", 0.75), ("linear", 0.85), ("linear", 0.95), ("linear", 1.0),
    ],

    # ---------- 7. 输出路径、可视化与知识库/文本诊断配置 ----------
    "OUT_DIR": str(Path(__file__).resolve().parent / "runs"),  # 结果、缓存、模型权重与图片保存根目录
    "KB_DIR": str(Path(__file__).resolve().parent / "knowledge_base"),                      # 本地轴承知识库与文献检索库目录（bearing_knowledge.json + bearing_literature.sqlite3）
    "ENABLE_KB_TEXT_DIAGNOSIS": True,                         # 是否启用因果文本生成 + 轴承知识库检索诊断引擎
    "SAVE_FIGURES": True,                           # 是否绘制混淆矩阵、五折箱线图、t-SNE/PCA
    "FIG_DPI": 300,                                 # 图片分辨率
    "TSNE_SINGLE_FOLD_MIN_TEST": 150,               # 单测试折样本数 >= 该阈值（如 UPATRAS 单折 585 条）时，直接用最佳折单空间测试集绘 t-SNE/PCA；
                                                    # 样本较少的数据集自动使用无监督 Procrustes 正交对齐后的全量 5-Fold OOF 特征，彻底消除五折多簇分裂
    "SAVE_BEST_FOLD_CKPT": True,                    # 是否保存每个数据集表现最佳折的权重文件
    "DEVICE": "auto",                               # "auto" | "cuda" | "cpu"
}


# ==============================================================================
# 二、物理频率网格与内嵌标准元数据（零外部本地文件依赖）
# ==============================================================================
FREQUENCIES = np.geomspace(5.0, 5000.0, 192)
WAVELET_FREQUENCIES = np.geomspace(40.0, 4500.0, 16)
WASSA_GRID = np.stack((np.arange(1, 193) / 8.0, np.arange(1, 193) * 3.125)).astype(np.float32)

# CWRU 官方测量编号 -> (故障类别, 载荷档位 0/1/2/3 HP)
CWRU_LABELS: dict[int, tuple[str, int]] = {
    97: ("healthy", 0), 98: ("healthy", 1), 99: ("healthy", 2), 100: ("healthy", 3),
    105: ("inner", 0), 106: ("inner", 1), 107: ("inner", 2), 108: ("inner", 3),
    109: ("inner", 0), 110: ("inner", 1), 111: ("inner", 2), 112: ("inner", 3),
    118: ("ball", 0), 119: ("ball", 1), 120: ("ball", 2), 121: ("ball", 3),
    122: ("ball", 0), 123: ("ball", 1), 124: ("ball", 2), 125: ("ball", 3),
    130: ("outer", 0), 131: ("outer", 1), 132: ("outer", 2), 133: ("outer", 3),
    135: ("outer", 0), 136: ("outer", 1), 137: ("outer", 2), 138: ("outer", 3),
    144: ("outer", 0), 145: ("outer", 1), 146: ("outer", 2), 147: ("outer", 3),
    148: ("outer", 0), 149: ("outer", 1), 150: ("outer", 2), 151: ("outer", 3),
    156: ("outer", 0), 158: ("outer", 1), 159: ("outer", 2), 160: ("outer", 3),
    161: ("outer", 0), 162: ("outer", 1), 163: ("outer", 2), 164: ("outer", 3),
    169: ("inner", 0), 170: ("inner", 1), 171: ("inner", 2), 172: ("inner", 3),
    174: ("inner", 0), 175: ("inner", 1), 176: ("inner", 2), 177: ("inner", 3),
    185: ("ball", 0), 186: ("ball", 1), 187: ("ball", 2), 188: ("ball", 3),
    189: ("ball", 0), 190: ("ball", 1), 191: ("ball", 2), 192: ("ball", 3),
    197: ("outer", 0), 198: ("outer", 1), 199: ("outer", 2), 200: ("outer", 3),
    201: ("outer", 0), 202: ("outer", 1), 203: ("outer", 2), 204: ("outer", 3),
    209: ("inner", 0), 210: ("inner", 1), 211: ("inner", 2), 212: ("inner", 3),
    213: ("inner", 0), 214: ("inner", 1), 215: ("inner", 2), 217: ("inner", 3),
    222: ("ball", 0), 223: ("ball", 1), 224: ("ball", 2), 225: ("ball", 3),
    226: ("ball", 0), 227: ("ball", 1), 228: ("ball", 2), 229: ("ball", 3),
    234: ("outer", 0), 235: ("outer", 1), 236: ("outer", 2), 237: ("outer", 3),
    238: ("outer", 0), 239: ("outer", 1), 240: ("outer", 2), 241: ("outer", 3),
    246: ("outer", 0), 247: ("outer", 1), 248: ("outer", 2), 249: ("outer", 3),
    250: ("outer", 0), 251: ("outer", 1), 252: ("outer", 2), 253: ("outer", 3),
    258: ("outer", 0), 259: ("outer", 1), 260: ("outer", 2), 261: ("outer", 3),
    262: ("outer", 0), 263: ("outer", 1), 264: ("outer", 2), 265: ("outer", 3),
    270: ("inner", 0), 271: ("inner", 1), 272: ("inner", 2), 273: ("inner", 3),
    274: ("inner", 0), 275: ("inner", 1), 276: ("inner", 2), 277: ("inner", 3),
    278: ("inner", 0), 279: ("inner", 1), 280: ("inner", 2), 281: ("inner", 3),
    282: ("ball", 0), 283: ("ball", 1), 284: ("ball", 2), 285: ("ball", 3),
    286: ("ball", 0), 287: ("ball", 1), 288: ("ball", 2), 289: ("ball", 3),
    290: ("ball", 0), 291: ("ball", 1), 292: ("ball", 2), 293: ("ball", 3),
    294: ("outer", 0), 295: ("outer", 1), 296: ("outer", 2), 297: ("outer", 3),
    298: ("outer", 0), 299: ("outer", 1), 300: ("outer", 2), 301: ("outer", 3),
    302: ("outer", 0), 305: ("outer", 1), 306: ("outer", 2), 307: ("outer", 3),
    309: ("outer", 1), 310: ("outer", 0), 311: ("outer", 2), 312: ("outer", 3),
    313: ("outer", 0), 315: ("outer", 0), 316: ("outer", 1), 317: ("outer", 2), 318: ("outer", 3),
    3001: ("inner", 0), 3002: ("inner", 1), 3003: ("inner", 2), 3004: ("inner", 3),
    3005: ("ball", 0), 3006: ("ball", 1), 3007: ("ball", 2), 3008: ("ball", 3),
}

CWRU_CANONICAL = ("BA", "DE", "FE")
HIT_CANONICAL = ("acceleration_3", "acceleration_4", "acceleration_5", "acceleration_6")
HUB_CANONICAL = ("X", "Y", "Z")
SDUST_CANONICAL = (
    "1:zcjxia:+X", "2:zcjxia:+Y", "3:zcjxia:+Z",
    "4:zcjshang:+X", "5:zcjshang:+Y", "6:zcjshang:+Z",
)

LABEL_DISPLAY_CN = {
    "healthy": "健康", "inner": "内圈", "outer": "外圈", "ball": "滚动体", "combined": "复合故障",
    "健康": "健康", "内圈故障": "内圈", "外圈故障": "外圈",
    "H": "健康", "I": "重度内圈", "O": "重度外圈", "B": "重度滚珠", "C": "重度复合",
    "0.5X_I": "中度内圈", "0.5X_O": "中度外圈", "0.5X_B": "中度滚珠", "0.5X_C": "中度复合",
    "NC": "NC", "IF0.2": "IF0.2", "IF0.4": "IF0.4", "IF0.6": "IF0.6",
    "OF0.2": "OF0.2", "OF0.4": "OF0.4", "OF0.6": "OF0.6",
    "RF0.2": "RF0.2", "RF0.4": "RF0.4", "RF0.6": "RF0.6",
    "Healthy": "健康",
    "Unbalance_3g": "不平衡3g", "Unbalance_5g": "不平衡5g",
    "Bolt_A_50": "螺栓A松50%", "Bolt_A_100": "螺栓A松100%",
    "Bolt_B_50": "螺栓B松50%", "Bolt_B_100": "螺栓B松100%",
    "Coupler_wear": "联轴器磨损",
}


# ==============================================================================
# 三、同步提取变换 (SET_Y) 与 5 视图多模态物理特征前端
# ==============================================================================

def set_y(values: np.ndarray, window_length: int | None = None, *,
          positions: np.ndarray | None = None, amp_threshold: float = 0.8):
    """严格复现 Yu Gang SET_Y.m 的同步提取时频变换，返回 (mask, SET, STFT, 瞬时频率估计)。"""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("SET 变换要求输入有限长度的一维实值信号")
    n = x.size
    bins = (n + 1) // 2
    length = (n + 4) // 8 if window_length is None else int(window_length)
    length += 1 - length % 2  # 保证窗长为奇数
    offsets = np.linspace(-0.5, 0.5, length) if length > 1 else np.array([0.5])
    gaussian = np.exp(-np.pi / (0.32 ** 2) * (offsets ** 2))
    derivative = -2.0 * np.pi / (0.32 ** 2) * offsets * gaussian
    half = length // 2
    span = min(half, bins - 1)
    lag = np.arange(-span, span + 1)
    locations = np.arange(n) if positions is None else np.asarray(positions)

    stft = np.empty((bins, len(locations)), dtype=np.complex128)
    omega = np.empty(stft.shape, dtype=np.float64)
    selected = np.empty(stft.shape, dtype=bool)
    threshold = amp_threshold * np.mean(np.abs(x))
    freq_indices = np.arange(bins)
    fft_locations = lag % n

    for start in range(0, len(locations), 32):
        block = slice(start, start + 32)
        samples = locations[block, None] + lag
        valid = (samples >= 0) & (samples < n)
        data = np.where(valid, x[np.clip(samples, 0, n - 1)], 0.0)
        frame = np.zeros((len(data), n))
        frame[:, fft_locations] = data * gaussian[half + lag]
        spectrum = rfft(frame, axis=-1)[:, :bins]
        frame[:, fft_locations] = data * derivative[half + lag]
        deriv_spectrum = rfft(frame, axis=-1)[:, :bins]
        with np.errstate(divide="ignore", invalid="ignore"):
            estimate = freq_indices + (n / length * 1j * deriv_spectrum / (2.0 * np.pi) / spectrum).real
        stft[:, block] = spectrum.T / (gaussian.sum() / 2.0)
        omega[:, block] = estimate.T
        selected[:, block] = ((np.abs(spectrum) > threshold) &
                              (np.abs(estimate - (freq_indices + 1)) < 0.5)).T
    return selected, stft * selected, stft, omega


def _fill_nonfinite(values: np.ndarray) -> np.ndarray:
    """线性插值修复极少数非有限采样点，保留原始物理幅值尺度。"""
    x = np.asarray(values, dtype=np.float64).copy()
    valid = np.isfinite(x)
    if not valid.all():
        known = np.flatnonzero(valid)
        if not known.size:
            raise ValueError("通道全为非有限值")
        x[~valid] = np.interp(np.flatnonzero(~valid), known, x[known])
    return x


def _cells(values: np.ndarray, count: int) -> list[np.ndarray]:
    return [part for part in np.array_split(values, count, axis=-1)]


def _effective_grids(eff_fs: int, target_fs: int) -> tuple[np.ndarray, np.ndarray]:
    """当原始采样率低于基准采样率（如 UPATRAS 1024 Hz）时，将频率网格自适应映射至 [0, eff_fs/2] 有效物理带宽。"""
    if eff_fs >= target_fs:
        return FREQUENCIES, WAVELET_FREQUENCIES
    scale = eff_fs / float(target_fs)
    freq_grid = np.geomspace(max(2.0, 5.0 * scale), 0.48 * eff_fs, 192)
    wav_grid = np.geomspace(max(8.0, 40.0 * scale), 0.45 * eff_fs, 16)
    return freq_grid, wav_grid


def _amplitude_features(amplitude: np.ndarray, frequency: np.ndarray,
                        freq_grid: np.ndarray = FREQUENCIES) -> np.ndarray:
    """将单边幅值谱投影到 192 个对数频率带，输出 (64, 6) 绝对与中值相对特征。"""
    edges = np.r_[freq_grid[0], np.sqrt(freq_grid[:-1] * freq_grid[1:]), freq_grid[-1]]
    indices = np.searchsorted(frequency, edges)
    spectrum = [
        amplitude[left:right].max() if right > left else np.interp(center, frequency, amplitude)
        for left, right, center in zip(indices[:-1], indices[1:], freq_grid)
    ]
    fft_feat = np.log1p(100.0 * np.asarray(spectrum))
    return np.stack((fft_feat, fft_feat - np.median(fft_feat)), axis=-1).reshape(64, 6).astype(np.float32)


IMPULSE_DIM = 75


def _impulse_moments(x: np.ndarray) -> list[float]:
    """提取无量纲高阶冲击矩：对数峭度、偏度、对数峰值因子、对数脉冲因子、对数裕度因子。"""
    centered = x - float(x.mean())
    rms = float(np.sqrt(np.mean(centered ** 2))) + 1e-12
    z = centered / rms
    az = np.abs(z)
    peak = float(np.max(az))
    return [
        float(np.log1p(np.mean(z ** 4))),
        float(np.mean(z ** 3)),
        float(np.log1p(peak)),
        float(np.log1p(peak / (float(np.mean(az)) + 1e-12))),
        float(np.log1p(peak / (float(np.mean(np.sqrt(az))) ** 2 + 1e-12))),
    ]


@lru_cache(maxsize=16)
def _get_impulse_filters(fs_eff: int):
    """按有效采样率自适应构建 5 个共振带带通滤波器与 6 频段包络调制网格。"""
    nyq = 0.5 * float(fs_eff)
    scale = min(1.0, float(fs_eff) / 12000.0)
    raw_bands = ((100.0, 1000.0), (1000.0, 2000.0), (2000.0, 3000.0), (3000.0, 4000.0), (4000.0, 5500.0))
    band_sos = []
    for lo, hi in raw_bands:
        lo_s = max(2.0, lo * scale)
        hi_s = min(0.95 * nyq, hi * scale)
        if hi_s <= lo_s + 2.0:
            hi_s = min(0.95 * nyq, lo_s + max(4.0, 0.08 * nyq))
        band_sos.append(signal.butter(4, (lo_s, hi_s), btype="bandpass", fs=float(fs_eff), output="sos"))

    raw_mod = ((5.0, 50.0), (50.0, 100.0), (100.0, 200.0), (200.0, 400.0), (400.0, 800.0), (800.0, 2000.0))
    mod_bands = tuple((max(1.0, lo * scale), max(2.0, min(0.92 * nyq, hi * scale))) for lo, hi in raw_mod)
    return tuple(band_sos), mod_bands


def extract_multiband_impulse(x_eff: np.ndarray, fs_eff: int) -> np.ndarray:
    """
    通用跨转速稳健轴承冲击物理块（75 维/通道，完全无标签依赖、自适应采样率）：
      全频带 5 阶冲击矩 + 5 个共振带 × [5 阶冲击矩 + 相对频带能量 + 包络变异系数 + 包络峭度 + 6 频段粗粒度包络调制谱比]
    """
    band_sos, mod_bands = _get_impulse_filters(int(fs_eff))
    n = len(x_eff)
    x_var = float(np.mean(x_eff ** 2)) + 1e-12
    taper = signal.windows.hann(n, sym=False)
    freq = np.fft.rfftfreq(n, 1.0 / float(fs_eff))
    can_filt = n >= 32
    mod_masks = [(freq >= lo) & (freq < hi) for lo, hi in mod_bands]

    filts = np.stack([signal.sosfiltfilt(sos, x_eff) if can_filt else x_eff for sos in band_sos], axis=0)
    envs = np.abs(signal.hilbert(filts, axis=-1))
    env_ac = (envs - envs.mean(axis=-1, keepdims=True)) * taper[None, :]
    powers = np.abs(np.fft.rfft(env_ac, axis=-1)) ** 2

    row = _impulse_moments(x_eff)
    for bi in range(len(band_sos)):
        filt = filts[bi]
        env = envs[bi]
        pwr = powers[bi]
        row.extend(_impulse_moments(filt))
        row.append(float(np.log(float(np.mean(filt ** 2)) / x_var + 1e-12)))
        row.append(float(np.log1p(float(env.std()) / (float(env.mean()) + 1e-12))))
        row.append(_impulse_moments(env)[0])
        energies = np.array([float(pwr[mk].sum()) + 1e-12 for mk in mod_masks], dtype=np.float64)
        row.extend(np.log(energies / float(energies.sum())).tolist())
    return np.asarray(row, dtype=np.float32)


def extract_window_5views(x_norm_native: np.ndarray, fs: int, cfg: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """
    对单个已完成原生采样率标准化的窗口提取 5 视图多模态物理特征：
      - View 0 (64, 6)  : Hilbert 瞬时包络时域分段均值与标准差
      - View 1 (64, 6)  : Hann 加窗单边 FFT 对数频带幅值与中值相对幅值
      - View 2 (64, 2)  : SET 16 对数频带 × 4 时段能量统计
      - View 3 (64, 2)  : SET 16 线性频带 × 4 时段能量统计
      - View 4 (64, 48) : 二维 SET 时频脊线图（供 SetMapEncoder 2D CNN 编码）
    说明：当 fs >= TARGET_SAMPLE_RATE 时重采样至基准 12 kHz；当 fs < TARGET_SAMPLE_RATE（如 UPATRAS 1024 Hz）时，
    保留原生采样率避免补零失真，并将频带网格自适应映射至 [0, fs/2] 全有效带宽。
    """
    target_fs = int(cfg["TARGET_SAMPLE_RATE"])
    fs_int = int(round(fs))
    if fs_int > target_fs:
        ratio = Fraction(target_fs, fs_int)
        x = signal.resample_poly(x_norm_native, ratio.numerator, ratio.denominator)
        fs_eff = target_fs
    else:
        x = x_norm_native
        fs_eff = fs_int
    x = x - x.mean()
    freq_grid, wav_grid = _effective_grids(fs_eff, target_fs)

    # 视图 0: Hilbert 包络统计（兼容 <192 采样点的极短 0.1s 低采样率窗口，防止空切片 NaN）
    envelope = np.abs(signal.hilbert(x))
    if len(envelope) < 192:
        src_idx = np.arange(len(envelope), dtype=np.float64)
        dst_idx = np.linspace(0.0, len(envelope) - 1, 384, dtype=np.float64)
        env_for_seg = np.interp(dst_idx, src_idx, envelope)
    else:
        env_for_seg = envelope
    segments = _cells(env_for_seg, 192)
    v_env = np.log1p(np.stack(([np.mean(p) for p in segments], [np.std(p) for p in segments]), axis=-1))
    v_env = v_env.reshape(64, 6).astype(np.float32)

    # 视图 1: 192 对数频带 FFT 谱
    taper = signal.windows.hann(len(x), sym=False)
    amp = 2.0 * np.abs(np.fft.rfft(x * taper)) / taper.sum()
    freq = np.fft.rfftfreq(len(x), 1.0 / fs_eff)
    v_fft = _amplitude_features(amp, freq, freq_grid)

    # 视图 2/3/4: SET 同步提取变换（对数频带 + 线性频带 + 64x48 二维时频图）
    n_t = int(cfg["SET_TIME_SAMPLES"])
    map_h, map_w = cfg["SET_MAP_SHAPE"]
    positions = np.linspace(0, len(x) - 1, min(len(x), n_t), dtype=int)
    _, extracted, _, _ = set_y(x, positions=positions, amp_threshold=float(cfg["SET_AMP_THRESHOLD"]))
    power = np.abs(extracted) ** 2
    hz = np.arange(len(power)) * (fs_eff / len(x))

    centers = wav_grid
    middle = np.sqrt(centers[:-1] * centers[1:])
    log_edges = np.r_[centers[0] ** 2 / middle[0], middle, centers[-1] ** 2 / middle[-1]]
    lin_edges = np.linspace(0.0, fs_eff / 2.0, 17)

    band_views = []
    for edges in (log_edges, lin_edges):
        bnds = np.searchsorted(hz, edges)
        bp = np.stack([
            power[l:r].sum(axis=0) if r > l else np.zeros(power.shape[1])
            for l, r in zip(bnds[:-1], bnds[1:])
        ])
        stats = [(c.mean(axis=-1), c.std(axis=-1)) for c in _cells(bp, 4)]
        band_views.append(np.log1p(100.0 * np.asarray(stats).transpose(2, 0, 1).reshape(64, 2)).astype(np.float32))

    # 二维 SET 时频图 (64 x 48)
    map_edges = np.linspace(0.0, fs_eff / 2.0, map_h + 1)
    map_bnds = np.searchsorted(hz, map_edges)
    grid = np.stack([
        power[l:r].max(axis=0) if r > l else np.zeros(power.shape[1])
        for l, r in zip(map_bnds[:-1], map_bnds[1:])
    ])
    if grid.shape[1] != map_w:
        cols = np.linspace(0, grid.shape[1] - 1, map_w, dtype=int)
        grid = grid[:, cols]
    v_map = np.log1p(100.0 * grid).astype(np.float32)
    v_imp = extract_multiband_impulse(x, fs_eff)

    return v_env, v_fft, band_views[0], band_views[1], v_map, v_imp


def observation_cue(views4: list[np.ndarray], mask: np.ndarray, eff_fs: int = 12000, target_fs: int = 12000) -> str:
    """从四视图实测统计量生成紧凑中文观测证据词元（注入 <obs> 提示词）。"""
    freq_grid, wav_grid = _effective_grids(eff_fs, target_fs)
    active = [v[mask].mean(axis=0) for v in views4[:4]]
    env = np.expm1(active[0].reshape(192, 2)[:, 0])
    fft = active[1].reshape(192, 2)[:, 0]
    log_b = active[2].reshape(16, 4, 2)[..., 0].mean(1)
    lin_b = active[3].reshape(16, 4, 2)[..., 0].mean(1)
    fft_hz = int(round(float(freq_grid[fft.argmax()])))
    log_hz = int(round(float(wav_grid[log_b.argmax()])))
    lin_lo = int(round(int(lin_b.argmax()) * eff_fs / 32.0))
    return f"包络{env.mean():.2f}峰{fft_hz}Hz对数{log_hz}Hz线性{lin_lo}Hz"


def physical_amplitude_stats(channel_dict: dict[int, np.ndarray], max_ch: int = 6) -> np.ndarray:
    """在物理幅值尺度下提取每通道 [log(RMS), log(Peak/RMS), Mean/RMS] 共 3*max_ch 维特征。"""
    out = np.zeros(3 * max_ch, dtype=np.float32)
    for slot, x in channel_dict.items():
        rms = max(float(np.sqrt(np.mean(x ** 2))), 1e-12)
        peak = float(np.max(np.abs(x)))
        out[3 * slot] = float(np.log(rms))
        out[3 * slot + 1] = float(np.log(max(peak / rms, 1.0)))
        out[3 * slot + 2] = float(np.mean(x)) / rms
    return out


# ==============================================================================
# 四、统一多数据集原始文件加载器（换路径即可跑 HIT / CWRU / HUB / 仿真 / SDUST / 自定义）
# ==============================================================================

@dataclass
class RawUnitTask:
    """单条独立样本单元的原始描述（所有子段属于同一个独立采集单元，绝不跨折泄漏）。"""
    unit_id: str
    label_name: str
    group_name: str
    fs: int
    # segments: list of dict[slot_idx -> 1D float64 physical array]
    segments: list[dict[int, np.ndarray]]


def _extract_unit_features(task: RawUnitTask, cfg: dict[str, Any]):
    """对单条独立采集单元提取 5 视图 SET 特征均值、通道掩码与物理幅值特征。"""
    max_ch = int(cfg["MAX_CHANNELS"])
    win_sec = float(cfg["WINDOW_SECONDS"])
    max_win = int(cfg["MAX_WINDOWS_PER_RECORD"])
    map_h, map_w = cfg["SET_MAP_SHAPE"]
    fs = int(task.fs)
    win_pts = max(64, int(round(fs * win_sec)))

    # 收集该采集单元内所有非重叠 1.0 s 窗口
    win_slots: list[dict[int, np.ndarray]] = []
    for seg in task.segments:
        L = len(next(iter(seg.values())))
        if L < win_pts:
            win_slots.append(seg)
        else:
            nw = L // win_pts
            starts = np.linspace(0, L - win_pts, min(nw, max_win), dtype=int)
            for st in starts:
                win_slots.append({ci: arr[st:st + win_pts] for ci, arr in seg.items()})

    # 若子段很多（如 HIT 单次采集含 18 个子段），均匀采样最多 max_win 个独立窗口
    if len(win_slots) > max_win:
        pick = np.linspace(0, len(win_slots) - 1, max_win, dtype=int)
        win_slots = [win_slots[i] for i in pick]

    v_sums = [
        np.zeros((max_ch, 64, 6), dtype=np.float64),
        np.zeros((max_ch, 64, 6), dtype=np.float64),
        np.zeros((max_ch, 64, 2), dtype=np.float64),
        np.zeros((max_ch, 64, 2), dtype=np.float64),
        np.zeros((max_ch, map_h, map_w), dtype=np.float64),
    ]
    imp_sum = np.zeros((max_ch, IMPULSE_DIM), dtype=np.float64)
    amp_sum = np.zeros(3 * max_ch, dtype=np.float64)
    ch_mask = np.zeros(max_ch, dtype=bool)

    for w_dict in win_slots:
        amp_sum += physical_amplitude_stats(w_dict, max_ch=max_ch)
        for slot, raw_arr in w_dict.items():
            ch_mask[slot] = True
            x_clean = _fill_nonfinite(raw_arr)
            std = float(x_clean.std())
            x_norm = (x_clean - x_clean.mean()) / max(std, 1e-12)
            feats = extract_window_5views(x_norm, fs, cfg)
            for vj in range(5):
                v_sums[vj][slot] += feats[vj]
            imp_sum[slot] += feats[5]

    denom = float(len(win_slots))
    views = [np.asarray(vs / denom, dtype=np.float32) for vs in v_sums]
    imp = np.asarray(imp_sum / denom, dtype=np.float32)
    amp = np.asarray(amp_sum / denom, dtype=np.float32)
    return task.unit_id, task.label_name, task.group_name, views, ch_mask, amp, imp


def _load_hit_tasks(root: Path) -> list[RawUnitTask]:
    """读取 HIT 原始 .npy（25 kHz, 4 通道），按每 18 连续子段合回 1 次独立采集单元（共 134 单元）。"""
    hit_cls = ("健康", "内圈故障", "外圈故障")
    npy_dir = root / "Full" if (root / "Full").is_dir() else root
    grouped: dict[str, list[tuple[str, str, dict[int, np.ndarray]]]] = defaultdict(list)
    for npy_path in sorted(npy_dir.glob("*.npy")):
        data = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        run = npy_path.stem
        for idx in range(len(data)):
            row = data[idx]
            unit_id = f"{run}/{idx // 18:03d}"
            label = hit_cls[int(row[7, 0])]
            grp = "high" if int(row[6, 0]) >= 4000 else "other"
            seg = {ci: np.asarray(row[2 + ci], dtype=np.float64) for ci in range(4)}
            grouped[unit_id].append((label, grp, seg))
    tasks = []
    for uid in sorted(grouped):
        rows = grouped[uid]
        tasks.append(RawUnitTask(uid, rows[0][0], rows[0][1], 25000, [r[2] for r in rows]))
    return tasks


def _load_cwru_tasks(root: Path, split_sparse: bool = True, n_folds: int = 5) -> list[RawUnitTask]:
    """读取 CWRU 原始 .mat（12/48 kHz, BA/DE/FE 通道），若某类记录数 < n_folds 则对长记录无重叠切半。"""
    raw_items = []
    for mat_path in sorted(root.rglob("*.mat")):
        if not mat_path.stem.isdigit():
            continue
        mid = int(mat_path.stem)
        if mid not in CWRU_LABELS:
            continue
        label, load_hp = CWRU_LABELS[mid]
        group_dir = mat_path.parent.name
        data = loadmat(str(mat_path), simplify_cells=True)
        signals_by_id: dict[int, dict[str, np.ndarray]] = {}
        for k, v in data.items():
            m = re.fullmatch(r"X(\d+)_(DE|FE|BA)_time", k, re.I)
            if m:
                signals_by_id.setdefault(int(m[1]), {})[m[2].upper()] = np.asarray(v, dtype=np.float64).reshape(-1)
        sid = mid
        if group_dir == "12k_Drive_End" and 3001 <= mid <= 3008 and len(signals_by_id) == 1:
            sid = next(iter(signals_by_id))
        if sid not in signals_by_id:
            continue
        fs = 48000 if group_dir in ("48k_Drive_End", "Normal_Baseline") else 12000
        seg = {CWRU_CANONICAL.index(ch): arr for ch, arr in sorted(signals_by_id[sid].items()) if ch in CWRU_CANONICAL}
        raw_items.append((f"{mid:04d}", label, f"load_{load_hp}", fs, seg))

    # 若某些类别样本数少于折数（例如 CWRU 健康仅 4 条，但每条长达 10~40 秒），将最长记录拆分为无重叠两半（间隔 2s 保护带）
    counts = Counter(it[1] for it in raw_items)
    tasks: list[RawUnitTask] = []
    for uid, label, grp, fs, seg in raw_items:
        L = len(next(iter(seg.values())))
        if split_sparse and counts[label] < n_folds and L >= int(fs * 6):
            guard = min(int(fs * 2), L // 10)
            mid_pt = L // 2
            s1 = {ci: arr[:mid_pt - guard // 2] for ci, arr in seg.items()}
            s2 = {ci: arr[mid_pt + guard // 2:] for ci, arr in seg.items()}
            tasks.append(RawUnitTask(f"{uid}_partA", label, grp, fs, [s1]))
            tasks.append(RawUnitTask(f"{uid}_partB", label, grp, fs, [s2]))
        else:
            tasks.append(RawUnitTask(uid, label, grp, fs, [seg]))
    return tasks


def _load_hub_tasks(root: Path) -> list[RawUnitTask]:
    """读取 HUB 原始 .xls DAQ 文本文件（25.6 kHz, X/Y/Z 三向通道，9 类故障 × 11 工况 = 99 记录）。"""
    xls_dir = root / "raw data" if (root / "raw data").is_dir() else root
    tasks: list[RawUnitTask] = []
    for path in sorted(xls_dir.glob("*.xls")):
        with path.open("rb") as stream:
            for _ in range(128):
                line = stream.readline().strip()
                if re.fullmatch(rb"Data[\t,]*", line) or line == b"Time (seconds) and Data Channels":
                    break
            else:
                continue
            pos = stream.tell()
            try:
                mat = np.loadtxt(stream, delimiter="\t", usecols=(0, 1, 2, 3, 4), ndmin=2)
            except ValueError:
                stream.seek(pos)
                mat = np.genfromtxt(stream, delimiter="\t", usecols=(0, 1, 2, 3, 4), dtype=np.float64, ndmin=2)
        parts = path.stem.split("_")
        bnd = 2 if parts[0] == "0.5X" else 1
        label = "_".join(parts[:bnd])
        grp = "_".join(parts[bnd:])
        seg = {ci: mat[:, 2 + ci].astype(np.float64) for ci in range(3)}
        tasks.append(RawUnitTask(path.stem, label, grp, 25600, [seg]))
    return tasks


def _load_simulation_h5_tasks(h5_path: Path) -> list[RawUnitTask]:
    """读取校准仿真 HDF5 文件（12 kHz, DE/FE 双通道，4 类 × 60 = 240 条独立波形）。"""
    tasks: list[RawUnitTask] = []
    with h5py.File(h5_path, "r") as f:
        for rid in sorted(f["records"].keys()):
            g = f["records"][rid]
            meta = json.loads(g.attrs["metadata"])
            fs = int(round(float(meta.get("sample_rate", meta.get("sampling_rate", 12000)))))
            label = str(meta["label"])
            seg = {CWRU_CANONICAL.index(ch): np.asarray(g[ch][:], dtype=np.float64)
                   for ch in g.keys() if ch in CWRU_CANONICAL}
            tasks.append(RawUnitTask(rid, label, "sim", fs, [seg]))
    return tasks


def _load_sdust_tasks(root: Path) -> list[RawUnitTask]:
    """读取 SDUST 6205 轴承 .mat（LMS Test.Lab Signal 结构体，25.6 kHz, 6 通道，10 类 × 37 工况 = 370 条）。"""
    cls_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    by_key: dict[tuple[str, str, str], Path] = {}
    for cdir in cls_dirs:
        cls = cdir.name
        for mp in sorted(cdir.glob("*.mat")):
            parts = mp.stem.split()
            if len(parts) < 3:
                continue
            sp = parts[1].replace("-", "~")
            ld = parts[2]
            key = (cls, sp, ld)
            if key not in by_key:
                by_key[key] = mp
    tasks: list[RawUnitTask] = []
    for (cls, sp, ld), mp in sorted(by_key.items()):
        d = loadmat(str(mp), squeeze_me=True, struct_as_record=False)
        sig = d["Signal"]
        fs = int(round(1.0 / float(sig.x_values.increment)))
        vals = np.asarray(sig.y_values.values, dtype=np.float64)
        names = [str(x).strip() for x in sig.function_record.name]
        idx = [names.index(c) for c in SDUST_CANONICAL]
        seg = {ci: vals[:, idx[ci]].copy() for ci in range(6)}
        tasks.append(RawUnitTask(f"{cls}__{sp}__{ld}", cls, f"{sp}_{ld}", fs, [seg]))
    return tasks


def _load_ottawa_tasks(root: Path) -> list[RawUnitTask]:
    """读取渥太华大学时变转速轴承数据集（200 kHz, Channel_1 振动加速度, 5 类 × 4 变速模式 × 3 次试验 = 60 条）。"""
    prefix_map = {"H": "healthy", "I": "inner", "O": "outer", "B": "ball", "C": "combined"}
    tasks: list[RawUnitTask] = []
    for mp in sorted(root.rglob("*.mat")):
        parts = mp.stem.split("-")
        if len(parts) < 3 or parts[0].upper() not in prefix_map:
            continue
        label = prefix_map[parts[0].upper()]
        grp = f"speed_{parts[1].upper()}"
        d = loadmat(str(mp), simplify_cells=True)
        if "Channel_1" not in d:
            continue
        vib = np.asarray(d["Channel_1"], dtype=np.float64).reshape(-1)
        tasks.append(RawUnitTask(mp.stem, label, grp, 200000, [{0: vib}]))
    return tasks


def _load_upatras_tasks(root: Path) -> list[RawUnitTask]:
    """读取帕特拉斯大学 UPATRAS 旋转机械变转速早期故障数据集（1024 Hz, 单通道, 8 类, 39 序列 × 75 转速 = 2925 条）。"""
    sig_dir = root / "signals" if (root / "signals").is_dir() else root
    tasks: list[RawUnitTask] = []
    for cdir in sorted(p for p in sig_dir.iterdir() if p.is_dir()):
        cls = cdir.name
        for fp in sorted(cdir.glob("*.csv")):
            with fp.open("r", encoding="utf-8") as f:
                header = [h.strip() for h in f.readline().split(",")]
            mat = np.loadtxt(fp, delimiter=",", skiprows=1, dtype=np.float64)
            dt = float(mat[1, 1] - mat[0, 1]) if mat.shape[0] > 1 and mat.shape[1] > 1 else (1.0 / 1024.0)
            fs = int(round(1.0 / dt)) if dt > 0 else 1024
            for col_i in range(2, mat.shape[1]):
                sp_name = header[col_i] if col_i < len(header) else f"col_{col_i}"
                tasks.append(RawUnitTask(f"{fp.stem}/{sp_name}", cls, fp.stem, fs, [{0: mat[:, col_i].copy()}]))
    return tasks


def _load_augmented_folder_tasks(root: Path, split_sparse: bool = True, n_folds: int = 5) -> list[RawUnitTask]:
    """
    读取由 augment_bearing_datasets.py 生成的增强数据集目录（含 metadata.json + 类别/*.npy）：
      - 严格保留每个样本的 valid_channels 有效通道掩码与采样率 sample_rate_hz；
      - 以 metadata.json 中的 record_id 作为防泄漏分组键（group_name），确保同一原始记录衍生的
        所有窗口在五折交叉验证中严格同进同出，绝不跨 Train/Val/Test 泄漏；
      - 若某类别的原始 record_id 数量少于折数（如 CWRU 健康态仅 4 条 40 s 长记录），按窗口时间位置
        将其均匀分为前半段 (_halfA) 与后半段 (_halfB) 两个无重叠时段组，保证每折均含全类别样本。
    """
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"增强目录缺少 metadata.json: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fs = int(meta["sample_rate_hz"])
    samples = meta["samples"]

    # 统计每类原始 record_id 集合，识别稀疏类别（如 CWRU healthy 仅 4 条）
    cls_rids: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        cls_rids[s["label"]].add(s["record_id"])
    sparse_classes = {c for c, rset in cls_rids.items() if split_sparse and len(rset) < n_folds}

    # 为稀疏类别计算每个 record_id 内各样本的时间位置中位数，按前半/后半切分无重叠组
    sparse_split_map: dict[int, str] = {}
    if sparse_classes:
        by_cls_rid: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
        for idx, s in enumerate(samples):
            if s["label"] not in sparse_classes:
                continue
            ops = s.get("aug_ops", [])
            crop_pos = None
            for op in ops:
                m = re.match(r"crop@(\d+)", str(op))
                if m:
                    crop_pos = float(m.group(1))
                    break
            if crop_pos is None:
                crop_pos = float(idx)
            by_cls_rid[(s["label"], s["record_id"])].append((idx, crop_pos))
        for (cls, rid), items in by_cls_rid.items():
            items.sort(key=lambda t: t[1])
            half = len(items) // 2
            for pos_i, (sample_idx, _) in enumerate(items):
                tag = "halfA" if pos_i < half else "halfB"
                sparse_split_map[sample_idx] = f"{cls}::{rid}_{tag}"

    tasks: list[RawUnitTask] = []
    for idx, s in enumerate(samples):
        arr = np.load(root / s["rel_path"], allow_pickle=False)
        valid = s.get("valid_channels", [True] * arr.shape[0])
        seg = {ci: arr[ci].astype(np.float64) for ci in range(min(arr.shape[0], 6)) if ci < len(valid) and valid[ci]}
        if not seg:
            seg = {0: arr[0].astype(np.float64)}
        grp_key = sparse_split_map.get(idx, f"{s['label']}::{s['record_id']}")
        tasks.append(RawUnitTask(s["rel_path"], s["label"], grp_key, fs, [seg]))
    return tasks


def _load_generic_folder_tasks(root: Path, fs: int = 12000) -> list[RawUnitTask]:
    """通用自定义数据集读取器：根目录下按类别名建子文件夹，支持 .npy / .csv / .mat 振动文件。"""
    tasks: list[RawUnitTask] = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        cls = cdir.name
        for fp in sorted(cdir.iterdir()):
            if not fp.is_file():
                continue
            arr = None
            suf = fp.suffix.lower()
            if suf == ".npy":
                arr = np.load(fp, allow_pickle=False)
            elif suf in (".csv", ".txt"):
                arr = np.loadtxt(fp, delimiter="," if suf == ".csv" else None)
            elif suf == ".mat":
                d = loadmat(str(fp), simplify_cells=True)
                nums = [np.asarray(v, dtype=np.float64) for k, v in d.items()
                        if not k.startswith("__") and isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) and v.size >= 512]
                if nums:
                    arr = max(nums, key=lambda a: a.size)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            elif arr.shape[0] > arr.shape[1]:
                arr = arr.T
            seg = {ci: arr[ci] for ci in range(min(arr.shape[0], 6))}
            tasks.append(RawUnitTask(f"{cls}/{fp.stem}", cls, "custom", fs, [seg]))
    return tasks


def load_or_extract_dataset(ds_name: str, ds_spec: dict[str, Any], cfg: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    """根据配置路径自动加载或提取 5 视图多模态 SET 特征并缓存至本地 HDF5。"""
    src_path = Path(ds_spec["path"])
    ds_type = ds_spec["type"]
    if not src_path.exists():
        raise FileNotFoundError(f"[{ds_name}] 配置的路径不存在，请检查 CONFIG['DATASET_REGISTRY']: {src_path}")

    # 缓存指纹包含路径 + 关键预处理超参数（只要修改路径或前端参数就会自动重新提取）
    sig_str = json.dumps({
        "feat_ver": "v3_clean_multiband_imp",
        "path": str(src_path.resolve()),
        "type": ds_type,
        "fs": cfg["TARGET_SAMPLE_RATE"],
        "win_s": cfg["WINDOW_SECONDS"],
        "max_w": cfg["MAX_WINDOWS_PER_RECORD"],
        "set_t": cfg["SET_TIME_SAMPLES"],
        "set_map": list(cfg["SET_MAP_SHAPE"]),
        "set_thr": cfg["SET_AMP_THRESHOLD"],
        "split_sparse": cfg["SPLIT_SPARSE_LONG_RECORDS"],
        "n_folds": cfg["N_FOLDS"],
    }, sort_keys=True)
    tag = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:8]
    cache_file = cache_dir / f"{ds_name}_{tag}_set5views_v3.h5"

    if cfg["USE_FEATURE_CACHE"] and cache_file.is_file():
        print(f"  [{ds_name}] 命中特征缓存，秒级加载: {cache_file.name}", flush=True)
        with h5py.File(cache_file, "r") as f:
            return {
                "units": json.loads(f.attrs["units"]),
                "label_names": json.loads(f.attrs["label_names"]),
                "groups": json.loads(f.attrs["groups"]),
                "classes": json.loads(f.attrs["classes"]),
                "eff_fs": int(f.attrs.get("eff_fs", cfg["TARGET_SAMPLE_RATE"])),
                "labels": f["labels"][:],
                "views": [f[f"v{j}"][:] for j in range(5)],
                "channel_mask": f["channel_mask"][:],
                "amplitude": f["amplitude"][:],
                "impulse": f["impulse"][:],
            }

    t0 = perf_counter()
    print(f"  [{ds_name}] 正在从原始路径读取并提取 5 视图 SET 多模态特征: {src_path}", flush=True)
    if ds_type == "hit":
        tasks = _load_hit_tasks(src_path)
    elif ds_type == "cwru":
        tasks = _load_cwru_tasks(src_path, split_sparse=bool(cfg["SPLIT_SPARSE_LONG_RECORDS"]), n_folds=int(cfg["N_FOLDS"]))
    elif ds_type == "hub":
        tasks = _load_hub_tasks(src_path)
    elif ds_type == "simulation_h5":
        tasks = _load_simulation_h5_tasks(src_path)
    elif ds_type == "sdust":
        tasks = _load_sdust_tasks(src_path)
    elif ds_type == "ottawa":
        tasks = _load_ottawa_tasks(src_path)
    elif ds_type == "upatras":
        tasks = _load_upatras_tasks(src_path)
    elif ds_type == "augmented_folder":
        tasks = _load_augmented_folder_tasks(src_path, split_sparse=bool(cfg["SPLIT_SPARSE_LONG_RECORDS"]), n_folds=int(cfg["N_FOLDS"]))
    elif ds_type == "generic_folder":
        tasks = _load_generic_folder_tasks(src_path, fs=int(ds_spec.get("fs", 12000)))
    else:
        raise ValueError(f"不支持的数据集类型: {ds_type}")

    eff_fs = min(int(tasks[0].fs), int(cfg["TARGET_SAMPLE_RATE"])) if tasks else int(cfg["TARGET_SAMPLE_RATE"])
    log_step = 300 if len(tasks) > 600 else 60
    print(f"  [{ds_name}] 共发现 {len(tasks)} 条独立采集单元 (eff_fs={eff_fs} Hz)，启动 {cfg['NUM_WORKERS']} 线程提取 SET 特征...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=int(cfg["NUM_WORKERS"])) as pool:
        for done_i, res in enumerate(pool.map(lambda tk: _extract_unit_features(tk, cfg), tasks), 1):
            results.append(res)
            if done_i % log_step == 0 or done_i == len(tasks):
                print(f"    [{ds_name}] 已完成 {done_i}/{len(tasks)} ({perf_counter() - t0:.1f}s)", flush=True)

    units = [r[0] for r in results]
    label_names = [r[1] for r in results]
    groups = [r[2] for r in results]
    classes = sorted(set(label_names))
    cls_to_id = {c: i for i, c in enumerate(classes)}
    labels = np.array([cls_to_id[c] for c in label_names], dtype=np.int64)
    views = [np.stack([r[3][j] for r in results]) for j in range(5)]
    channel_mask = np.stack([r[4] for r in results])
    amplitude = np.stack([r[5] for r in results])
    impulse = np.stack([r[6] for r in results])

    if cfg["USE_FEATURE_CACHE"]:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".h5.part")
        with h5py.File(tmp, "w") as f:
            f.attrs["units"] = json.dumps(units, ensure_ascii=False)
            f.attrs["label_names"] = json.dumps(label_names, ensure_ascii=False)
            f.attrs["groups"] = json.dumps(groups, ensure_ascii=False)
            f.attrs["classes"] = json.dumps(classes, ensure_ascii=False)
            f.attrs["eff_fs"] = eff_fs
            f.create_dataset("labels", data=labels)
            for j in range(5):
                f.create_dataset(f"v{j}", data=views[j], compression="lzf")
            f.create_dataset("channel_mask", data=channel_mask)
            f.create_dataset("amplitude", data=amplitude)
            f.create_dataset("impulse", data=impulse, compression="lzf")
        tmp.replace(cache_file)
        print(f"  [{ds_name}] 特征已缓存至 {cache_file.name}（总耗时 {perf_counter() - t0:.1f}s）", flush=True)

    return {
        "units": units, "label_names": label_names, "groups": groups, "classes": classes, "eff_fs": eff_fs,
        "labels": labels, "views": views, "channel_mask": channel_mask,
        "amplitude": amplitude, "impulse": impulse,
    }


# ==============================================================================
# 五、MM-SET-WASSA 核心神经网络架构（编码器 + 2D SET 编码器 + 原型对齐解码器）
# ==============================================================================

def pool_tokens(tokens: torch.Tensor, regions: int = 16) -> torch.Tensor:
    """保留 16 个粗粒度频带局部均值 + 全窗口均值与标准差。"""
    local = tokens.reshape(len(tokens), regions, -1, tokens.shape[-1]).mean(2).flatten(1)
    return torch.cat((local, tokens.mean(1), tokens.std(1, unbiased=False)), dim=-1)


class OrderAttention(nn.Module):
    """WASSA 物理距离、谐波与边带引导多头自注意力模块。"""

    def __init__(self, width: int, heads: int, variant: str = "physics"):
        super().__init__()
        self.heads = heads
        self.width = width
        self.variant = variant
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        init_tau = torch.linspace(-3.0, 0.3, heads)
        self.raw_tau = nn.Parameter(init_tau)
        self.relation_scale = nn.Parameter(torch.full((heads, 2), -1.0))
        self.reliability = nn.Linear(1, heads)

    def forward(self, x: torch.Tensor, coordinate: torch.Tensor,
                order_mask: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, self.heads, width // self.heads
                                   ).permute(2, 0, 3, 1, 4).unbind(0)
        logits = q @ k.transpose(-2, -1) / math.sqrt(width // self.heads)
        delta = (coordinate[:, :, None] - coordinate[:, None, :]).abs()
        if self.variant != "vanilla":
            norm_dist = delta / coordinate[:, -1, None, None].clamp_min(1e-6)
            tau = F.softplus(self.raw_tau) + 0.01
            logits = logits - norm_dist[:, None] / tau[None, :, None, None]
        if self.variant in ("physics", "harmonic", "sideband"):
            lower = torch.minimum(coordinate[:, :, None], coordinate[:, None, :])
            upper = torch.maximum(coordinate[:, :, None], coordinate[:, None, :])
            harmonic = torch.maximum(
                torch.exp(-0.5 * ((upper - 2.0 * lower) / 0.30) ** 2),
                torch.exp(-0.5 * ((upper - 3.0 * lower) / 0.38) ** 2),
            ) * (lower >= 1.0)
            sideband = torch.exp(-0.5 * ((delta - 1.0) / 0.22) ** 2)
            if self.variant == "harmonic":
                sideband = torch.zeros_like(sideband)
            elif self.variant == "sideband":
                harmonic = torch.zeros_like(harmonic)
            relation = torch.stack((harmonic, sideband), dim=1)
            learned = torch.einsum("bkij,hk->bhij", relation, F.softplus(self.relation_scale))
            gate = self.reliability(strength[..., None]).transpose(1, 2).sigmoid()
            logits = logits + learned * gate[..., None] * order_mask[:, None, None, None]
        attended = logits.softmax(-1) @ v
        return self.output(attended.transpose(1, 2).reshape(batch, tokens, width))


class WASSABlock(nn.Module):
    def __init__(self, width: int, heads: int, variant: str):
        super().__init__()
        self.attention = OrderAttention(width, heads, variant)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x, coordinate, order_mask, strength):
        x = x + self.attention(self.norm1(x), coordinate, order_mask, strength)
        return x + self.ffn(self.norm2(x))


class SetMapEncoder(nn.Module):
    """三层 2D 卷积编码器：将 (64 x 48) 二维 SET 时频脊线图编码为 64 个物理时频 token。"""

    def __init__(self, width: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, width, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((16, 4)),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.net(image.unsqueeze(1))
        return feat.flatten(2).transpose(1, 2)  # (N, 64, width)


class MultiViewWASSA(nn.Module):
    """5 视图多模态物理注意力编码器（4 物理视图 + 可选 2D SET 时频图编码器）。"""

    def __init__(self, num_classes: int, cfg: dict[str, Any]):
        super().__init__()
        self.use_tfr_image = bool(cfg["USE_TFR_IMAGE"])
        self.num_views = 5 if self.use_tfr_image else 4
        width = int(cfg["WASSA_WIDTH"])
        heads = int(cfg["WASSA_HEADS"])
        depth = int(cfg["WASSA_DEPTH"])
        fusion_dim = int(cfg["FUSION_DIM"])
        dropout = float(cfg["DROPOUT"])
        max_ch = int(cfg["MAX_CHANNELS"])
        target_fs = int(cfg["TARGET_SAMPLE_RATE"])

        self.adapters = nn.ModuleList(nn.Linear(w, width) for w in (6, 6, 2, 2))
        self.map_encoder = SetMapEncoder(width) if self.use_tfr_image else None
        self.view_embed = nn.Parameter(torch.randn(self.num_views, 1, width) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.pos_mlp = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(WASSABlock(width, heads, str(cfg["WASSA_VARIANT"])) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

        # 构建各视图对应的物理频率与时间坐标
        t_axis = torch.arange(64, dtype=torch.float32) / 63.0
        fft_axis = torch.tensor(FREQUENCIES.reshape(64, 3).mean(-1), dtype=torch.float32)
        log_axis = torch.tensor(WAVELET_FREQUENCIES, dtype=torch.float32).repeat_interleave(4)
        lin_axis = (torch.arange(16, dtype=torch.float32) + 0.5).repeat_interleave(4) * target_fs / 32.0
        coord_rows = [t_axis + 1.0 / 64.0, fft_axis, log_axis, lin_axis]
        temp_rows = [
            t_axis, torch.zeros_like(t_axis),
            torch.arange(4, dtype=torch.float32).repeat(16) / 3.0,
            torch.arange(4, dtype=torch.float32).repeat(16) / 3.0,
        ]
        if self.use_tfr_image:
            coord_rows.append(lin_axis.clone())
            temp_rows.append(torch.arange(4, dtype=torch.float32).repeat(16) / 3.0)
        self.register_buffer("coordinates", torch.stack(coord_rows))
        self.register_buffer("temporal", torch.stack(temp_rows)[..., None])

        pooled_per_view = (16 + 2) * width  # 16 regions + mean + std = 18 * width
        self.fusion = nn.Sequential(
            nn.Linear(self.num_views * pooled_per_view, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
        )
        self.phys_dim = 3 + IMPULSE_DIM
        self.phys_encoder = nn.Sequential(
            nn.Linear(self.phys_dim, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
        )
        self.native = nn.Sequential(
            nn.Linear(max_ch * fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )
        self.binary = nn.Linear(2 * fusion_dim, 2)

    def encode_channels(self, views: list[torch.Tensor], channel_mask: torch.Tensor,
                        phys: torch.Tensor | None = None) -> torch.Tensor:
        batch, channels = channel_mask.shape
        tokens = [adp(v) for adp, v in zip(self.adapters, views[:4])]
        if self.use_tfr_image:
            mv = views[4]
            m_tok = self.map_encoder(mv.reshape(batch * channels, *mv.shape[-2:]))
            tokens.append(m_tok.reshape(batch, channels, 64, -1))
        x = torch.stack(tokens, dim=2)
        x = x + self.view_embed[None, None] + self.time_mlp(self.temporal)[None, None]
        x = x.reshape(batch * channels * self.num_views, 64, -1)
        coords = self.coordinates[None, None].expand(batch, channels, -1, -1).reshape(-1, 64)
        x = x + self.pos_mlp((coords / coords[:, -1:])[..., None])
        order_mask = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        strength = torch.zeros((len(x), 64), device=x.device)
        for blk in self.blocks:
            x = blk(x, coords, order_mask, strength)
        pooled = pool_tokens(self.norm(x)).reshape(batch, channels, -1)
        ch_feat = self.fusion(pooled)
        if phys is not None:
            ch_feat = ch_feat + 0.5 * self.phys_encoder(phys)
        return ch_feat * channel_mask[..., None]

    def forward(self, views: list[torch.Tensor], channel_mask: torch.Tensor,
                phys: torch.Tensor | None = None):
        ch = self.encode_channels(views, channel_mask, phys=phys)
        denom = channel_mask.sum(1, keepdim=True).clamp_min(1)
        mean = ch.sum(1) / denom
        var = ((ch - mean[:, None]) ** 2 * channel_mask[..., None]).sum(1) / denom
        shared = torch.cat((mean, (var + 1e-6).sqrt()), dim=-1)
        return self.native(ch.flatten(1)), self.binary(shared), shared


# ---------- 原型对齐与因果文本解码器（SignalAligner + SignalTextDecoder） ----------
PROMPT_START = "这段信号的模型判断是"
STATUS_QUESTION = "请根据这段信号判断当前部件的状态。"
STATUS_FORMS = (PROMPT_START + "{state}。<score><conditions>", PROMPT_START + "{state}。<score>")
STATUS_QUESTIONS = (
    "这个轴承是什么状态？", "现在正常吗？", "看一下这段振动", "能判断故障吗？", STATUS_QUESTION
)
TOKEN_RE = re.compile(r"<[^<>\n]+>|.", re.S)


def make_vocab(dataset_name: str, states: tuple[str, ...], include_evidence: bool = True) -> dict[str, int]:
    tokens = {
        "<begin>", "<answer>", "<end>", f"<{dataset_name}>", "<intent:状态>",
        *[f"<state:{s}>" for s in states],
    }
    for form in STATUS_FORMS:
        tokens.update(TOKEN_RE.findall(form.replace("{state}", "")))
    for q in STATUS_QUESTIONS:
        tokens.update(q)
    tokens.update("\n")
    if include_evidence:
        tokens.add("<obs>")
        tokens.update("0123456789.-Hz包络峰对数线性")
    return {tok: i for i, tok in enumerate(("<pad>", "<unk>", *sorted(tokens)))}


def encode_tokens(tokens, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(t, vocab["<unk>"]) for t in tokens]


def make_prompt(dataset_name: str, question: str, vocab: dict[str, int], evidence_cue: str = "") -> list[int]:
    obs = (["<obs>", *list(evidence_cue[:36])] if evidence_cue and "<obs>" in vocab else [])
    toks = ["<begin>", f"<{dataset_name}>", "<intent:状态>", *obs, "\n", *list(question[-42:]), "<answer>"]
    return encode_tokens(toks, vocab)


def response_tokens(form: str, vocab: dict[str, int], label_idx: int, states: tuple[str, ...]) -> list[int]:
    filled = form.replace("{state}", f"<state:{states[label_idx]}>")
    return encode_tokens(TOKEN_RE.findall(filled) + ["<end>"], vocab)


def pad_ids(rows: list[list[int]], device: torch.device) -> torch.Tensor:
    return nn.utils.rnn.pad_sequence([torch.tensor(r, dtype=torch.long) for r in rows], batch_first=True).to(device)


class SignalAligner(nn.Module):
    """将多模态信号共享嵌入与类别锚点对齐至文本状态原型空间，生成前缀嵌入。"""

    def __init__(self, feature_dim: int, state_count: int, width: int = 96, prefix: int = 4, use_proto_proj: bool = True):
        super().__init__()
        self.width = width
        self.prefix = prefix
        self.project = nn.Sequential(nn.Linear(feature_dim + state_count, width), nn.GELU(), nn.LayerNorm(width))
        self.proto_proj = nn.Linear(width, width) if use_proto_proj else None
        self.to_prefix = nn.Linear(2 * width, prefix * width)
        self.prefix_norm = nn.LayerNorm(width)

    def forward(self, sig_feat: torch.Tensor, anchor: torch.Tensor, text_prototypes: torch.Tensor):
        z = self.project(torch.cat((sig_feat, anchor.clamp(-12.0, 12.0) / 12.0), dim=-1))
        protos = self.proto_proj(text_prototypes) if self.proto_proj is not None else text_prototypes
        similarity = F.normalize(z, dim=-1) @ F.normalize(protos, dim=-1).T
        aligned = anchor + 0.15 * similarity
        semantic = aligned.softmax(-1) @ protos
        prefix = self.to_prefix(torch.cat((z, semantic), dim=-1)).reshape(len(z), self.prefix, self.width)
        return self.prefix_norm(prefix), similarity, aligned


class SignalTextDecoder(nn.Module):
    """轻量因果 Transformer 解码器：融合对齐前缀嵌入与实测提示词输出状态概率与诊断表述。"""

    def __init__(self, vocab: dict[str, int], feature_dim: int, states: tuple[str, ...], cfg: dict[str, Any]):
        super().__init__()
        width = int(cfg["DECODER_WIDTH"])
        prefix = int(cfg["DECODER_PREFIX"])
        heads = int(cfg["DECODER_HEADS"])
        layers = int(cfg["DECODER_LAYERS"])
        dropout = float(cfg["DECODER_DROPOUT"])
        max_text = 160

        self.states = tuple(states)
        self.prefix = prefix
        self.token = nn.Embedding(len(vocab), width, padding_idx=0)
        self.position = nn.Embedding(prefix + max_text, width)
        self.aligner = SignalAligner(feature_dim, len(states), width=width, prefix=prefix,
                                     use_proto_proj=bool(cfg["USE_PROTO_PROJ"]))
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        self.output_bias = nn.Parameter(torch.zeros(len(vocab)))
        self.register_buffer("state_ids", torch.tensor([vocab[f"<state:{s}>"] for s in states], dtype=torch.long))
        self.register_buffer("causal", torch.ones(prefix + max_text, prefix + max_text, dtype=torch.bool).triu(1))

    def forward(self, ids: torch.Tensor, sig_feat: torch.Tensor, anchor: torch.Tensor):
        prototypes = self.token(self.state_ids)
        prefix, similarity, aligned = self.aligner(sig_feat, anchor, prototypes)
        x = torch.cat((prefix, self.token(ids)), dim=1)
        n = x.size(1)
        x = x + self.position(torch.arange(n, device=x.device))
        hidden = self.decoder(x, mask=self.causal[:n, :n], is_causal=True)
        logits = F.linear(hidden[:, self.prefix:], self.token.weight, self.output_bias)
        return logits, similarity, aligned

    @torch.inference_mode()
    def predict_probs(self, prompts: list[list[int]], sig_feat: torch.Tensor,
                      anchor: torch.Tensor, vocab: dict[str, int]) -> torch.Tensor:
        start_ids = encode_tokens(PROMPT_START, vocab)
        rows = [p + start_ids for p in prompts]
        ids = pad_ids(rows, sig_feat.device)
        logits, _, aligned = self(ids, sig_feat, anchor)
        batch = torch.arange(len(rows), device=ids.device)
        last = torch.tensor([len(r) - 1 for r in rows], device=ids.device)
        tok_scores = logits[batch, last][:, self.state_ids]
        scores = aligned + 0.20 * (tok_scores / 4.0).tanh()
        return scores.softmax(-1)

    @torch.inference_mode()
    def generate_diagnosis_tokens(self, prompt_ids: list[int], sig_feat: torch.Tensor,
                                  anchor: torch.Tensor, vocab: dict[str, int],
                                  max_new_tokens: int = 32) -> dict[str, Any]:
        """自回归因果解码生成模型原生诊断词元序列（从 <answer> 逐步解码至 <end>）。"""
        id_to_tok = {i: t for t, i in vocab.items()}
        end_id = vocab.get("<end>", -1)
        pad_id = vocab.get("<pad>", 0)
        seq = list(prompt_ids)
        gen_ids: list[int] = []
        gen_logprobs: list[float] = []
        max_ctx = self.position.num_embeddings - self.prefix

        for _ in range(max_new_tokens):
            if len(seq) >= max_ctx:
                break
            ids_t = torch.tensor([seq], dtype=torch.long, device=sig_feat.device)
            logits, _, _ = self(ids_t, sig_feat, anchor)
            step_logits = logits[0, -1].clone()
            step_logits[pad_id] = -1e9
            logp = F.log_softmax(step_logits, dim=-1)
            nxt = int(logp.argmax().item())
            gen_ids.append(nxt)
            gen_logprobs.append(float(logp[nxt].item()))
            seq.append(nxt)
            if nxt == end_id:
                break

        toks = [id_to_tok.get(i, "<unk>") for i in gen_ids]
        raw_text = "".join(t for t in toks if t != "<end>")
        state_tok = next((t for t in toks if t.startswith("<state:") and t.endswith(">")), None)
        decoded_state = state_tok[len("<state:"):-1] if state_tok else None
        return {
            "tokens": toks,
            "raw_text": raw_text,
            "decoded_state": decoded_state,
            "mean_logprob": float(np.mean(gen_logprobs)) if gen_logprobs else 0.0,
        }

    @torch.inference_mode()
    def score_form_nll(self, prompt_ids: list[int], form_text: str, state_name: str,
                       sig_feat: torch.Tensor, anchor: torch.Tensor, vocab: dict[str, int]) -> float:
        """利用因果解码器计算候选诊断文本模板的负对数似然，用于自动选择最优表述形式。"""
        filled = form_text.replace("{state}", f"<state:{state_name}>")
        suf = encode_tokens(TOKEN_RE.findall(filled) + ["<end>"], vocab)
        seq = list(prompt_ids) + suf[:-1]
        tgts = suf
        ids_t = torch.tensor([seq], dtype=torch.long, device=sig_feat.device)
        logits, _, _ = self(ids_t, sig_feat, anchor)
        # 仅对响应片段计算平均 NLL
        resp_logits = logits[0, len(prompt_ids) - 1:len(prompt_ids) - 1 + len(tgts)]
        tgt_t = torch.tensor(tgts, dtype=torch.long, device=sig_feat.device)
        return float(F.cross_entropy(resp_logits, tgt_t).item())


# ==============================================================================
# 六、三阶段训练 + 验证集选参的多块 RBF 核读出（单折完整训练与推理）
# ==============================================================================

def _fit_view_scalers(views: list[np.ndarray], ch_mask: np.ndarray, train_mask: np.ndarray) -> list[dict[str, np.ndarray]]:
    """仅在训练折上拟合各视图标准化统计量（严格防测试泄漏）。"""
    scalers = []
    for branch, v in enumerate(views):
        active = v[train_mask][ch_mask[train_mask]]
        if branch == 4:
            mean = active.mean(axis=(0, 2), keepdims=True)[0]
            scale = np.maximum(active.std(axis=(0, 2), keepdims=True)[0], 1e-6)
        else:
            mean = active.mean(axis=(0, 1))
            scale = np.maximum(active.std(axis=(0, 1)), 1e-6)
        scalers.append({"mean": mean.astype(np.float32), "scale": scale.astype(np.float32)})
    return scalers


def _scale_views(views: list[np.ndarray], ch_mask: np.ndarray,
                 scalers: list[dict[str, np.ndarray]], device: torch.device) -> list[torch.Tensor]:
    out = []
    for x, sc in zip(views, scalers):
        z = np.clip((x - sc["mean"]) / sc["scale"], -8.0, 8.0).astype(np.float32)
        z[~ch_mask] = 0.0
        out.append(torch.from_numpy(z).to(device))
    return out


@torch.inference_mode()
def _encode_all(model: MultiViewWASSA, v_tensors: list[torch.Tensor], ch_tensor: torch.Tensor,
                phys_tensor: torch.Tensor | None = None):
    model.eval()
    n = len(ch_tensor)
    nats, bins, lats, pens = [], [], [], []
    for st in range(0, n, 32):
        sl = slice(st, st + 32)
        vb = [v[sl] for v in v_tensors]
        cb = ch_tensor[sl]
        pb = phys_tensor[sl] if phys_tensor is not None else None
        nat, bi, lat = model(vb, cb, phys=pb)
        chan = model.encode_channels(vb, cb, phys=pb)
        pen = model.native[:2](chan.flatten(1))
        nats.append(nat.cpu().numpy())
        bins.append(bi.cpu().numpy())
        lats.append(lat.cpu().numpy())
        pens.append(pen.cpu().numpy())
    return np.concatenate(nats), np.concatenate(bins), np.concatenate(lats), np.concatenate(pens)


def _kernel_blocks(views: list[np.ndarray], ch_mask: np.ndarray,
                   impulse: np.ndarray | None, amp: np.ndarray,
                   use_impulse: bool, use_amp: bool) -> list[np.ndarray]:
    """
    构建纯净多块物理 RBF 核读出特征块（零神经训练标签偏差，可在开发集上做无偏内部 Group-CV）：
      [0] 192 对数频带 FFT 谱（剔除低信噪比时域包络噪声与转速敏感细频带干扰）
      [1] SET 对数/线性多尺度 + 2D 时频图池化
      [2] 多频带高阶冲击统计块（5 共振带峭度/脉冲/裕度 + 6 频段粗粒度包络调制谱比）
      [3] 原生/物理幅值统计块（log RMS, log Peak/RMS, Mean/RMS）
    """
    n = len(ch_mask)
    m4 = ch_mask[:, :, None, None].astype(np.float32)
    m3 = ch_mask[:, :, None].astype(np.float32)
    fft_blk = (views[1] * m4).reshape(n, -1)

    set_parts = [(views[2] * m4).reshape(n, -1), (views[3] * m4).reshape(n, -1)]
    if len(views) >= 5:
        h, w = views[4].shape[-2:]
        gh, gw = max(1, h // 8), max(1, w // 8)
        pooled = views[4][:, :, :gh * 8, :gw * 8].reshape(n, views[4].shape[1], 8, gh, 8, gw).mean(axis=(3, 5))
        set_parts.append((pooled * m4).reshape(n, -1))
    set_blk = np.concatenate(set_parts, axis=1)

    blocks = [fft_blk, set_blk]
    if use_impulse and impulse is not None:
        blocks.append((impulse * m3).reshape(n, -1))
    else:
        blocks.append(np.zeros((n, 1), dtype=np.float32))
    if use_amp:
        blocks.append(amp)
    else:
        blocks.append(np.zeros((n, 1), dtype=np.float32))
    return blocks


def _standardize_blocks(blocks: list[np.ndarray], fit_mask: np.ndarray):
    """按拟合集标准化各物理块，并自动过滤零方差空闲通道列，使不同通道数数据集的距离尺度严格一致。"""
    scalers, scaled = [], []
    for b in blocks:
        m = b[fit_mask].mean(0)
        raw_s = b[fit_mask].std(0)
        active = raw_s > 1e-6
        s = np.maximum(raw_s, 0.05)
        z = np.clip((b - m) / s, -8.0, 8.0).astype(np.float64)
        z[:, ~active] = 0.0
        active_dim = max(int(active.sum()), 1)
        scalers.append({
            "mean": m.astype(np.float64),
            "scale": s.astype(np.float64),
            "active": active,
            "active_dim": active_dim,
        })
        scaled.append(z)
    return scalers, scaled


def _multi_rbf_kernel(a_list: list[np.ndarray], b_list: list[np.ndarray],
                      weights, active_dims: list[int], gamma: float) -> np.ndarray:
    total_w = sum(w for w, _ in zip(weights, a_list) if w > 0)
    dist = sum(
        w * cdist(a, b, "sqeuclidean") / max(d, 1)
        for w, a, b, d in zip(weights, a_list, b_list, active_dims) if w > 0
    )
    return np.exp(-gamma * dist / max(total_w, 1e-8))


def _fuse_probs(dec_probs: np.ndarray, k_scores: np.ndarray, mode: str, wf: float) -> np.ndarray:
    """校准温度后的神经–物理概率融合：对神经低概率下限截断，防止单点过自信误差压制高置信物理核。"""
    if mode == "neural-only":
        return dec_probs
    p_kern = softmax(6.0 * k_scores, axis=1)
    if mode == "linear":
        if wf >= 1.0 - 1e-9:
            return p_kern
        return (1.0 - wf) * dec_probs + wf * p_kern
    # log-linear: 下限截断 0.01，避免过自信神经预测(-27.6)直接淹没物理核置信度
    return softmax(np.log(np.clip(dec_probs, 0.01, 1.0)) + 5.0 * wf * k_scores, axis=1)


def _solve_ridge(k_tr: np.ndarray, k_ev: np.ndarray, y_tr: np.ndarray,
                 n_cls: int, ridge: float, device: torch.device | None = None):
    onehot_tr = np.eye(n_cls, dtype=np.float64)[y_tr]
    use_gpu = (device is not None and device.type == "cuda" and len(y_tr) >= 256)
    if use_gpu:
        k_tr_t = torch.from_numpy(k_tr).to(device=device, dtype=torch.float64)
        k_ev_t = torch.from_numpy(k_ev).to(device=device, dtype=torch.float64)
        eye_t = torch.eye(len(y_tr), dtype=torch.float64, device=device)
        oh_t = torch.from_numpy(onehot_tr).to(device=device, dtype=torch.float64)
        alpha_t = torch.linalg.solve(k_tr_t + ridge * eye_t, oh_t)
        scores_ev = (k_ev_t @ alpha_t).cpu().numpy()
        return alpha_t.cpu().numpy(), scores_ev
    alpha = np.linalg.solve(k_tr + ridge * np.eye(len(y_tr), dtype=np.float64), onehot_tr)
    return alpha, k_ev @ alpha


def _fit_kernel_readout(dec_probs: np.ndarray, blocks: list[np.ndarray], labels: np.ndarray,
                        train_mask: np.ndarray, val_mask: np.ndarray, n_cls: int, cfg: dict[str, Any],
                        groups: np.ndarray | None = None, seed: int = 67,
                        device: torch.device | None = None):
    """
    严格防泄漏三步物理核读出（全程 GPU 加速距离与 float64 线性求解）：
      Step 4A: 在完整开发集（Train + Val）上执行内部 K 折分组交叉验证（默认 8 折，小工况集自动近留一工况），
               无偏挑选最优纯物理核超参 (weights, gamma, ridge)，彻底消除小验证集过拟合；
      Step 4B: 严格在 Train 上拟合选定物理核、在未见 Val 上以宏观 F1 + 准确率 + Brier 分数校准神经–物理融合权重；
      Step 4C: 用全部开发集（Train + Val = 100% 非测试样本）重拟合最终物理核参考集与岭回归系数。
    """
    dev_mask = train_mask | val_mask
    dev_idx = np.flatnonzero(dev_mask)
    y_dev = labels[dev_idx]
    eye_cls = np.eye(n_cls, dtype=np.float64)
    onehot_dev = eye_cls[y_dev]
    n_in_cfg = int(cfg.get("KERNEL_INNER_FOLDS", 8))

    # 构建内部交叉验证划分（严格继承原始 record_id 分组防泄漏）
    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    if groups is not None:
        g_dev = groups[dev_idx]
        min_g = min(len(set(g_dev[y_dev == c].tolist())) for c in range(n_cls))
        k_in = min(n_in_cfg, min_g)
        if k_in >= 2:
            sgk = StratifiedGroupKFold(n_splits=k_in, shuffle=True, random_state=seed + 777)
            for itr, iva in sgk.split(np.zeros(len(dev_idx)), y_dev, g_dev):
                if len(itr) > 0 and len(iva) > 0:
                    inner_splits.append((itr, iva))
    else:
        min_c = min(int((y_dev == c).sum()) for c in range(n_cls))
        k_in = min(n_in_cfg, min_c)
        if k_in >= 2:
            skf = StratifiedKFold(n_splits=k_in, shuffle=True, random_state=seed + 777)
            for itr, iva in skf.split(np.zeros(len(dev_idx)), y_dev):
                if len(itr) > 0 and len(iva) > 0:
                    inner_splits.append((itr, iva))

    if not inner_splits:
        tr_loc = np.flatnonzero(train_mask[dev_idx])
        va_loc = np.flatnonzero(val_mask[dev_idx])
        inner_splits = [(tr_loc, va_loc)]

    use_gpu = (device is not None and device.type == "cuda" and len(dev_idx) >= 256)

    # 预计算各内部折标准化距离矩阵（GPU torch.cdist 秒级计算，每个物理块只算一次）
    fold_cache = []
    if use_gpu:
        b_tensors = [torch.from_numpy(b).to(device=device, dtype=torch.float64) for b in blocks]
        for itr, iva in inner_splits:
            tr_t = torch.from_numpy(dev_idx[itr]).to(device)
            va_t = torch.from_numpy(dev_idx[iva]).to(device)
            d_tr, d_va = [], []
            for bt in b_tensors:
                x_tr = bt[tr_t]
                m = x_tr.mean(0, keepdim=True)
                rs = x_tr.std(0, unbiased=False, keepdim=True)
                act = rs > 1e-6
                s = torch.clamp(rs, min=0.05)
                z_tr = torch.clamp((x_tr - m) / s, -8.0, 8.0) * act
                z_va = torch.clamp((bt[va_t] - m) / s, -8.0, 8.0) * act
                ad = max(int(act.sum().item()), 1)
                d_tr.append(torch.cdist(z_tr, z_tr, p=2.0).pow_(2).div_(ad))
                d_va.append(torch.cdist(z_va, z_tr, p=2.0).pow_(2).div_(ad))
            fold_cache.append({
                "iva": iva, "d_tr": d_tr, "d_va": d_va,
                "eye": torch.eye(len(itr), dtype=torch.float64, device=device),
                "oh": torch.from_numpy(eye_cls[labels[dev_idx[itr]]]).to(device),
            })
    else:
        for itr, iva in inner_splits:
            in_tr_mask = np.zeros(len(labels), dtype=bool)
            in_tr_mask[dev_idx[itr]] = True
            sc_in, sc_blocks = _standardize_blocks(blocks, in_tr_mask)
            tr_g, va_g = dev_idx[itr], dev_idx[iva]
            d_tr = [cdist(sb[tr_g], sb[tr_g], "sqeuclidean") / sc["active_dim"] for sb, sc in zip(sc_blocks, sc_in)]
            d_va = [cdist(sb[va_g], sb[tr_g], "sqeuclidean") / sc["active_dim"] for sb, sc in zip(sc_blocks, sc_in)]
            fold_cache.append({
                "iva": iva, "d_tr": d_tr, "d_va": d_va,
                "eye": np.eye(len(tr_g), dtype=np.float64),
                "oh": eye_cls[labels[tr_g]],
            })

    # Step 4A: 内部交叉验证选出最优物理核 (weights, gamma, ridge)
    best_kern_key = (-1.0, -1.0, -1e9)
    best_kern_cfg = None
    has_active_block = [int((b[dev_mask].std(0) > 1e-6).sum()) > 0 for b in blocks]

    for weights in cfg["KERNEL_WEIGHT_GRID"]:
        w_use = [float(w) if ok else 0.0 for w, ok in zip(weights[:len(blocks)], has_active_block)]
        total_w = sum(w for w in w_use if w > 0)
        if total_w <= 0:
            continue
        comb_folds = []
        for fc in fold_cache:
            dtr_c = sum(w * d for w, d in zip(w_use, fc["d_tr"]) if w > 0) / total_w
            dva_c = sum(w * d for w, d in zip(w_use, fc["d_va"]) if w > 0) / total_w
            comb_folds.append((fc["iva"], dtr_c, dva_c, fc["eye"], fc["oh"]))

        for gamma in cfg["KERNEL_GAMMA_GRID"]:
            if use_gpu:
                k_folds = [(iva, torch.exp(-gamma * dtr), torch.exp(-gamma * dva), eye, oh)
                           for iva, dtr, dva, eye, oh in comb_folds]
            else:
                k_folds = [(iva, np.exp(-gamma * dtr), np.exp(-gamma * dva), eye, oh)
                           for iva, dtr, dva, eye, oh in comb_folds]

            for ridge in cfg["KERNEL_RIDGE_GRID"]:
                oof_dev = np.zeros((len(dev_idx), n_cls), dtype=np.float64)
                covered = np.zeros(len(dev_idx), dtype=bool)
                for iva, ktr, kva, eye, oh in k_folds:
                    if use_gpu:
                        alpha_t = torch.linalg.solve(ktr + ridge * eye, oh)
                        oof_dev[iva] = (kva @ alpha_t).cpu().numpy()
                    else:
                        alpha_np = np.linalg.solve(ktr + ridge * eye, oh)
                        oof_dev[iva] = kva @ alpha_np
                    covered[iva] = True
                y_ev = y_dev[covered]
                sc_ev = oof_dev[covered]
                yp = sc_ev.argmax(1)
                f1 = float(f1_score(y_ev, yp, labels=list(range(n_cls)), average="macro", zero_division=0))
                acc = float(accuracy_score(y_ev, yp))
                mse = float(np.mean((sc_ev - onehot_dev[covered]) ** 2))
                key = (round(f1, 5), round(acc, 5), -mse)
                if key > best_kern_key:
                    best_kern_key = key
                    best_kern_cfg = {
                        "weights": w_use, "gamma": float(gamma), "ridge": float(ridge),
                        "inner_cv_f1": round(f1, 5), "inner_cv_acc": round(acc, 5),
                    }

    if best_kern_cfg is None:
        return None

    # Step 4B: 严格在 Train 上拟合选定物理核、在未见 Val 上以宏观 F1 + 准确率 + Brier 校准融合权重
    sc_tr, z_tr_blocks = _standardize_blocks(blocks, train_mask)
    ad_tr = [sc["active_dim"] for sc in sc_tr]
    k_tr_tr = _multi_rbf_kernel([z[train_mask] for z in z_tr_blocks], [z[train_mask] for z in z_tr_blocks],
                                best_kern_cfg["weights"], ad_tr, best_kern_cfg["gamma"])
    k_va_tr = _multi_rbf_kernel([z[val_mask] for z in z_tr_blocks], [z[train_mask] for z in z_tr_blocks],
                                best_kern_cfg["weights"], ad_tr, best_kern_cfg["gamma"])
    _, scores_va = _solve_ridge(k_tr_tr, k_va_tr, labels[train_mask], n_cls, best_kern_cfg["ridge"], device=device)

    y_va = labels[val_mask]
    oh_va = eye_cls[y_va]
    p_va = dec_probs[val_mask]

    def _val_score(p):
        yp = p.argmax(1)
        f1 = float(f1_score(y_va, yp, labels=list(range(n_cls)), average="macro", zero_division=0))
        acc = float(accuracy_score(y_va, yp))
        brier = float(np.mean((p - oh_va) ** 2))
        return (round(f1, 4), round(acc, 4), -brier)

    neural_key = _val_score(p_va)
    best_fuse_key = (-1.0, -1.0, -1e9, -1.0)
    best_fuse = None
    for mode, wf in cfg["KERNEL_FUSION_GRID"]:
        post = _fuse_probs(p_va, scores_va, mode, float(wf))
        f1_v, acc_v, neg_brier = _val_score(post)
        # 在 Brier 相近时适度偏好更高的无偏全开发集物理核权重，避免早停验证集乐观偏差压制物理核
        key = (f1_v, acc_v, round(neg_brier, 4), float(wf))
        if key > best_fuse_key:
            best_fuse_key = key
            best_fuse = (mode, float(wf))

    # 仅当无偏内部 CV 准确率显著低于神经网络（>5%）且神经网络在验证集上严格更优时才回退纯神经
    if best_fuse is None or (
        best_kern_cfg["inner_cv_acc"] < neural_key[1] - 0.05
        and (neural_key[0], neural_key[1]) > (best_fuse_key[0], best_fuse_key[1])
    ):
        return None

    # Step 4C: 用全部开发集（Train + Val，100% 非测试样本）重拟合最终物理核读出
    sc_dev, z_dev_blocks = _standardize_blocks(blocks, dev_mask)
    ad_dev = [sc["active_dim"] for sc in sc_dev]
    refs_dev = [z[dev_mask] for z in z_dev_blocks]
    k_dev_dev = _multi_rbf_kernel(refs_dev, refs_dev, best_kern_cfg["weights"], ad_dev, best_kern_cfg["gamma"])
    alpha_dev, _ = _solve_ridge(k_dev_dev, k_dev_dev[:1], labels[dev_mask], n_cls, best_kern_cfg["ridge"], device=device)

    return {
        "config": {
            **best_kern_cfg,
            "mode": best_fuse[0],
            "weight": best_fuse[1],
            "inner_folds": len(inner_splits),
            "refit_n_dev": int(dev_mask.sum()),
        },
        "scalers": sc_dev,
        "refs": refs_dev,
        "alpha": alpha_dev,
    }


def _unpack_readout_refs(bundle):
    """兼容无损 zlib 压缩的轻量部署权重，首次推理时自动解压还原至内存。"""
    if bundle is None:
        return None
    if "refs" not in bundle and "refs_zlib" in bundle:
        import zlib
        refs = []
        for meta in bundle["refs_zlib"]:
            raw = zlib.decompress(meta["bytes"])
            arr = np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(tuple(meta["shape"])).copy()
            refs.append(arr)
        bundle["refs"] = refs
    return bundle


def _apply_kernel_readout(dec_probs: np.ndarray, blocks: list[np.ndarray], bundle) -> tuple[np.ndarray, np.ndarray | None]:
    if bundle is None:
        return dec_probs, None
    bundle = _unpack_readout_refs(bundle)
    scaled = []
    adims = []
    for b, sc in zip(blocks, bundle["scalers"]):
        z = np.clip((b - sc["mean"]) / sc["scale"], -8.0, 8.0).astype(np.float64)
        z[:, ~sc["active"]] = 0.0
        scaled.append(z)
        adims.append(sc["active_dim"])
    cfg = bundle["config"]
    k_scores = _multi_rbf_kernel(scaled, bundle["refs"], cfg["weights"], adims, cfg["gamma"]) @ bundle["alpha"]
    post = _fuse_probs(dec_probs, k_scores, cfg["mode"], cfg["weight"])
    return post.astype(np.float32), k_scores.astype(np.float32)


def train_and_eval_one_fold(
    ds_name: str, ds_data: dict[str, Any],
    train_mask: np.ndarray, val_mask: np.ndarray, test_mask: np.ndarray,
    fold_seed: int, device: torch.device, cfg: dict[str, Any],
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """在单折划分上完成 MM-SET-WASSA 三阶段训练 + 多块 RBF 核读出，并在严格隔离测试折上评估。"""
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)

    use_img = bool(cfg["USE_TFR_IMAGE"])
    views_use = ds_data["views"] if use_img else ds_data["views"][:4]
    ch_mask = ds_data["channel_mask"]
    labels = ds_data["labels"]
    amp = ds_data["amplitude"]
    classes = tuple(ds_data["classes"])
    n_cls = len(classes)

    # 识别健康类索引（用于辅助二分类健康/故障损失）
    healthy_idx = next(
        (i for i, c in enumerate(classes) if c.lower() in ("healthy", "h", "nc", "normal") or "健康" in c),
        0,
    )
    binary_y = (labels != healthy_idx).astype(np.int64)

    scalers = _fit_view_scalers(views_use, ch_mask, train_mask)
    v_t = _scale_views(views_use, ch_mask, scalers, device)
    ch_t = torch.from_numpy(ch_mask).to(device)
    y_t = torch.from_numpy(labels).to(device)
    b_t = torch.from_numpy(binary_y).to(device)

    # 构建每通道物理幅值 + 多频带冲击残差输入（严格仅在训练折拟合标准化参数，零泄漏）
    max_ch = int(cfg["MAX_CHANNELS"])
    amp_ch = amp.reshape(len(labels), max_ch, 3)
    imp_ch = ds_data.get("impulse")
    if imp_ch is None:
        imp_ch = np.zeros((len(labels), max_ch, IMPULSE_DIM), dtype=np.float32)
    phys_raw = np.concatenate((amp_ch, imp_ch), axis=-1).astype(np.float32)
    phys_active = phys_raw[train_mask][ch_mask[train_mask]]
    phys_mean = phys_active.mean(axis=0).astype(np.float32)
    phys_scale = np.maximum(phys_active.std(axis=0), 0.05).astype(np.float32)
    phys_z = np.clip((phys_raw - phys_mean) / phys_scale, -8.0, 8.0).astype(np.float32)
    phys_z[~ch_mask] = 0.0
    phys_t = torch.from_numpy(phys_z).to(device)

    tr_idx = np.flatnonzero(train_mask)
    va_idx = np.flatnonzero(val_mask)

    cls_cnt = np.bincount(labels[tr_idx], minlength=n_cls)
    w_cls = torch.tensor(len(tr_idx) / (n_cls * np.maximum(cls_cnt, 1)), dtype=torch.float32, device=device)
    bin_cnt = np.bincount(binary_y[tr_idx], minlength=2)
    w_bin = torch.tensor(len(tr_idx) / (2 * np.maximum(bin_cnt, 1)), dtype=torch.float32, device=device)

    # -------------------- 阶段一：训练多模态 WASSA 编码器 --------------------
    model = MultiViewWASSA(n_cls, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["ENC_LR"]), weight_decay=float(cfg["ENC_WEIGHT_DECAY"]))
    best_vloss, best_enc, stale = float("inf"), None, 0
    bs = max(int(cfg["BATCH_SIZE"]), 64 if len(tr_idx) >= 1200 else (32 if len(tr_idx) >= 500 else 16))

    for ep in range(1, int(cfg["ENC_MAX_EPOCHS"]) + 1):
        losses = []
        for sel, is_tr in ((rng.permutation(tr_idx), True), (va_idx, False)):
            model.train(is_tr)
            lsum = 0.0
            with torch.set_grad_enabled(is_tr):
                for st in range(0, len(sel), bs):
                    ids = sel[st:st + bs]
                    n_out, b_out, _ = model([v[ids] for v in v_t], ch_t[ids], phys=phys_t[ids])
                    loss = F.cross_entropy(n_out, y_t[ids], weight=w_cls) + 0.5 * F.cross_entropy(b_out, b_t[ids], weight=w_bin)
                    if is_tr:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["GRAD_CLIP"]))
                        opt.step()
                    lsum += float(loss.detach()) * len(ids)
            losses.append(lsum / len(sel))
        if losses[1] < best_vloss - 1e-3:
            best_vloss, stale = losses[1], 0
            best_enc = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(cfg["ENC_PATIENCE"]) and ep >= 12:
                break
    model.load_state_dict(best_enc)
    model.eval()

    # -------------------- 阶段二：训练原型对齐因果解码器 --------------------
    nat, _, lat, _ = _encode_all(model, v_t, ch_t, phys_t)
    f_mean = lat[train_mask].mean(axis=0).astype(np.float32)
    f_scale = np.where(lat[train_mask].std(axis=0) > 1e-8, lat[train_mask].std(axis=0), 1.0).astype(np.float32)
    z_feat = np.clip((lat - f_mean) / f_scale, -6.0, 6.0).astype(np.float32)
    anchors = (nat - nat.mean(axis=1, keepdims=True)).astype(np.float32)

    use_obs = bool(cfg["USE_OBS_PROMPT"])
    vocab = make_vocab(ds_name, classes, include_evidence=use_obs)
    eff_fs = int(ds_data.get("eff_fs", cfg["TARGET_SAMPLE_RATE"]))
    cues = [observation_cue([v[i] for v in views_use[:4]], ch_mask[i], eff_fs, int(cfg["TARGET_SAMPLE_RATE"]))
            for i in range(len(labels))] if use_obs else [""] * len(labels)

    torch.manual_seed(fold_seed)
    decoder = SignalTextDecoder(vocab, lat.shape[1], classes, cfg).to(device)
    opt_d = torch.optim.AdamW(decoder.parameters(), lr=float(cfg["DEC_LR"]), weight_decay=float(cfg["DEC_WEIGHT_DECAY"]))

    z_t = torch.from_numpy(z_feat).to(device)
    a_t = torch.from_numpy(anchors).to(device)
    dec_bs = max(int(cfg["DEC_BATCH_SIZE"]), 128 if len(tr_idx) >= 1200 else 64)

    def _build_pairs(sel_idx, is_val):
        pairs = []
        for off, row_i in enumerate(sel_idx):
            q = STATUS_QUESTIONS[-1] if is_val else STATUS_QUESTIONS[int(rng.integers(0, len(STATUS_QUESTIONS) - 1))]
            fm = STATUS_FORMS[off % len(STATUS_FORMS)] if is_val else STATUS_FORMS[int(rng.integers(0, len(STATUS_FORMS)))]
            pr = make_prompt(ds_name, q, vocab, evidence_cue=cues[row_i])
            suf = response_tokens(fm, vocab, int(labels[row_i]), classes)
            pairs.append((int(row_i), pr + suf[:-1], [-100] * (len(pr) - 1) + suf))
        if not is_val:
            rng.shuffle(pairs)
        return pairs

    val_pairs = _build_pairs(va_idx, True)
    best_dloss, best_dec, dstale = float("inf"), None, 0
    for ep in range(1, int(cfg["DEC_MAX_EPOCHS"]) + 1):
        tr_pairs = _build_pairs(tr_idx, False)
        dlosses = []
        for pairs, is_tr in ((tr_pairs, True), (val_pairs, False)):
            decoder.train(is_tr)
            lsum = 0.0
            with torch.set_grad_enabled(is_tr):
                for st in range(0, len(pairs), dec_bs):
                    rows, inps, outs = zip(*pairs[st:st + dec_bs])
                    rlist = list(rows)
                    ids = pad_ids(list(inps), device)
                    tgts = nn.utils.rnn.pad_sequence([torch.tensor(o, dtype=torch.long) for o in outs],
                                                     batch_first=True, padding_value=-100).to(device)
                    logits, sim, _ = decoder(ids, z_t[rlist], a_t[rlist])
                    loss = F.cross_entropy(logits.flatten(0, 1), tgts.flatten()) + 0.35 * F.cross_entropy(8.0 * sim, y_t[rlist])
                    if is_tr:
                        opt_d.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(decoder.parameters(), float(cfg["GRAD_CLIP"]))
                        opt_d.step()
                    lsum += float(loss.detach()) * len(rlist)
            dlosses.append(lsum / len(pairs))
        if dlosses[1] < best_dloss - 1e-3:
            best_dloss, dstale = dlosses[1], 0
            best_dec = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
        else:
            dstale += 1
            if dstale >= int(cfg["DEC_PATIENCE"]):
                break
    decoder.load_state_dict(best_dec)

    # -------------------- 阶段三：端到端多模态联合微调 --------------------
    joint_epochs = int(cfg["JOINT_EPOCHS"])
    if joint_epochs > 0:
        f_mean_t = torch.from_numpy(f_mean).to(device)
        f_scale_t = torch.from_numpy(f_scale).to(device)
        start_toks = encode_tokens(PROMPT_START, vocab)
        prompts_joint = [make_prompt(ds_name, STATUS_QUESTION, vocab, evidence_cue=cues[i]) + start_toks
                         for i in range(len(labels))]
        opt_j = torch.optim.AdamW([
            {"params": model.parameters(), "lr": float(cfg["JOINT_ENC_LR"]), "weight_decay": float(cfg["ENC_WEIGHT_DECAY"])},
            {"params": decoder.parameters(), "lr": float(cfg["JOINT_DEC_LR"]), "weight_decay": float(cfg["DEC_WEIGHT_DECAY"])},
        ])
        best_jloss = float("inf")
        best_pair = (
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()},
        )
        for _ in range(1, joint_epochs + 1):
            jlosses = []
            for sel, is_tr in ((rng.permutation(tr_idx), True), (va_idx, False)):
                model.train(is_tr)
                decoder.train(is_tr)
                lsum = 0.0
                with torch.set_grad_enabled(is_tr):
                    for st in range(0, len(sel), bs):
                        ids = sel[st:st + bs]
                        n_out, _, f_out = model([v[ids] for v in v_t], ch_t[ids], phys=phys_t[ids])
                        loss_e = F.cross_entropy(n_out, y_t[ids], weight=w_cls)
                        zf = torch.clamp((f_out - f_mean_t) / f_scale_t, -6.0, 6.0)
                        anc = n_out - n_out.mean(dim=1, keepdim=True)
                        b_pr = [prompts_joint[i] for i in ids]
                        id_t = pad_ids(b_pr, device)
                        logits, _, aligned = decoder(id_t, zf, anc)
                        b_ar = torch.arange(len(ids), device=device)
                        last_p = torch.tensor([len(p) - 1 for p in b_pr], device=device)
                        st_logits = logits[b_ar, last_p][:, decoder.state_ids]
                        comb = aligned + 0.20 * (st_logits / 4.0).tanh()
                        loss_d = F.cross_entropy(comb, y_t[ids], weight=w_cls)
                        loss = loss_e + loss_d
                        if is_tr:
                            opt_j.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(decoder.parameters()), float(cfg["GRAD_CLIP"]))
                            opt_j.step()
                        lsum += float(loss.detach()) * len(ids)
                jlosses.append(lsum / len(sel))
            if jlosses[1] < best_jloss - 1e-4:
                best_jloss = jlosses[1]
                best_pair = (
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()},
                )
        model.load_state_dict(best_pair[0])
        decoder.load_state_dict(best_pair[1])

    model.eval()
    decoder.eval()

    # -------------------- 推理 + 阶段四：开发集内部 Group-CV 选参的多块物理核读出 --------------------
    nat, _, lat, pen = _encode_all(model, v_t, ch_t, phys_t)
    z_all = np.clip((lat - f_mean) / f_scale, -6.0, 6.0).astype(np.float32)
    anc_all = (nat - nat.mean(axis=1, keepdims=True)).astype(np.float32)

    dec_probs = []
    for st in range(0, len(labels), 32):
        sl = slice(st, st + 32)
        prs = [make_prompt(ds_name, STATUS_QUESTION, vocab, evidence_cue=cues[i]) for i in range(st, min(len(labels), st + 32))]
        p = decoder.predict_probs(prs, torch.from_numpy(z_all[sl]).to(device), torch.from_numpy(anc_all[sl]).to(device), vocab)
        dec_probs.append(p.cpu().numpy())
    dec_probs = np.concatenate(dec_probs, axis=0)

    blocks = _kernel_blocks(
        views_use, ch_mask,
        ds_data.get("impulse"), amp,
        use_impulse=bool(cfg.get("USE_IMPULSE_DEMOD", True)),
        use_amp=bool(cfg["USE_RAW_AMPLITUDE"]),
    )
    readout = _fit_kernel_readout(
        dec_probs, blocks, labels, train_mask, val_mask, n_cls, cfg,
        groups=groups, seed=fold_seed, device=device,
    )
    probs, k_scores = _apply_kernel_readout(dec_probs, blocks, readout)
    learned_feat = pen.astype(np.float32)
    if k_scores is not None:
        pen_s = (pen - pen.mean(0, keepdims=True)) / (pen.std(0, keepdims=True) + 1e-6)
        ks_s = (k_scores - k_scores.mean(0, keepdims=True)) / (k_scores.std(0, keepdims=True) + 1e-6)
        learned_feat = np.concatenate((pen_s / np.sqrt(pen.shape[1]), 1.6 * ks_s / np.sqrt(ks_s.shape[1])), axis=1).astype(np.float32)

    y_te = labels[test_mask]
    p_te = probs[test_mask]
    yp = p_te.argmax(1)
    metrics = {
        "accuracy": float(accuracy_score(y_te, yp)),
        "macro_f1": float(f1_score(y_te, yp, labels=list(range(n_cls)), average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_te, yp, labels=list(range(n_cls)), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_te, yp, labels=list(range(n_cls)), average="macro", zero_division=0)),
        "correct": int((y_te == yp).sum()),
        "n": int(len(y_te)),
    }

    return {
        "metrics": metrics,
        "test_probs": p_te,
        "test_learned_feat": learned_feat[test_mask],
        "pen_all": pen.astype(np.float32),
        "k_scores_all": k_scores.astype(np.float32) if k_scores is not None else None,
        "kernel_config": readout["config"] if readout is not None else None,
        "checkpoint": {
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "decoder_state": {k: v.detach().cpu() for k, v in decoder.state_dict().items()},
            "vocab": vocab, "classes": classes, "scalers": scalers,
            "phys_mean": phys_mean, "phys_scale": phys_scale,
            "feat_mean": f_mean, "feat_scale": f_scale, "readout": readout,
        },
    }


# ==============================================================================
# 七、每个数据集的严格分层五折交叉验证主控逻辑
# ==============================================================================

def _split_dev_train_val(dev_idx: np.ndarray, labels: np.ndarray, val_ratio: float,
                         rng: np.random.Generator, groups: np.ndarray | None = None):
    """在 4 折开发集内按类别分层划出验证集；若提供 groups（原始记录 ID），则严格按记录分组划出验证集，零同源泄漏。"""
    tr_list, va_list = [], []
    if groups is not None:
        for cls_id in np.unique(labels[dev_idx]):
            cls_rows = dev_idx[labels[dev_idx] == cls_id]
            cls_grps = np.unique(groups[cls_rows]).copy()
            rng.shuffle(cls_grps)
            if len(cls_grps) <= 1:
                tr_list.extend(cls_rows.tolist())
            else:
                n_vg = max(1, min(len(cls_grps) - 1, int(round(len(cls_grps) * val_ratio))))
                va_set = set(cls_grps[:n_vg].tolist())
                for r in cls_rows:
                    if groups[r] in va_set:
                        va_list.append(int(r))
                    else:
                        tr_list.append(int(r))
        return np.array(tr_list, dtype=np.int64), np.array(va_list, dtype=np.int64)

    for cls_id in np.unique(labels[dev_idx]):
        cls_rows = dev_idx[labels[dev_idx] == cls_id].copy()
        rng.shuffle(cls_rows)
        if len(cls_rows) == 1:
            tr_list.extend(cls_rows)
        else:
            n_val = max(1, min(len(cls_rows) - 1, int(round(len(cls_rows) * val_ratio))))
            va_list.extend(cls_rows[:n_val])
            tr_list.extend(cls_rows[n_val:])
    return np.array(tr_list, dtype=np.int64), np.array(va_list, dtype=np.int64)


def run_dataset_5fold_cv(ds_name: str, ds_data: dict[str, Any], device: torch.device,
                         cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """对单个数据集执行完整五折交叉验证（增强数据自动启用按原始 record_id 分组防泄漏 StratifiedGroupKFold）。"""
    n_folds = int(cfg["N_FOLDS"])
    seed = int(cfg["SEED"])
    labels = ds_data["labels"]
    classes = ds_data["classes"]
    groups = np.asarray(ds_data["groups"])
    n_samples = len(labels)
    n_cls = len(classes)

    # 当多条增强样本共享同一原始记录 record_id 且每类原始记录组数 >= n_folds 时，严格启用分组防泄漏五折交叉验证
    n_uniq_groups = len(set(groups.tolist()))
    use_group_cv = (
        n_uniq_groups < n_samples
        and all(len(set(groups[labels == ci].tolist())) >= n_folds for ci in range(n_cls))
    )
    if use_group_cv:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(np.zeros(n_samples), labels, groups)
        cv_tag = f"StratifiedGroupKFold by record_id, 原始记录组={n_uniq_groups}"
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(np.zeros(n_samples), labels)
        cv_tag = "StratifiedKFold"

    oof_probs = np.zeros((n_samples, n_cls), dtype=np.float32)
    oof_pen_aligned = None
    oof_ks = np.zeros((n_samples, n_cls), dtype=np.float32)
    has_ks = True
    ref_pen_centered = None
    fold_metrics = []
    best_fold_acc = -1.0
    best_fold_idx = 1
    best_fold_test_idx = None
    best_fold_test_feat = None
    best_ckpt = None

    print(f"\n================ [{ds_name}] 启动 {n_folds} 折交叉验证 (n={n_samples}, K={n_cls} | {cv_tag}) ================", flush=True)
    for fold_i, (dev_idx, test_idx) in enumerate(split_iter, 1):
        t0 = perf_counter()
        rng_fold = np.random.default_rng(seed + fold_i * 101)
        tr_idx, va_idx = _split_dev_train_val(
            dev_idx, labels, float(cfg["VAL_RATIO_IN_DEV"]), rng_fold,
            groups=groups if use_group_cv else None,
        )

        tr_mask = np.zeros(n_samples, dtype=bool)
        va_mask = np.zeros(n_samples, dtype=bool)
        te_mask = np.zeros(n_samples, dtype=bool)
        tr_mask[tr_idx] = True
        va_mask[va_idx] = True
        te_mask[test_idx] = True

        res = train_and_eval_one_fold(
            ds_name, ds_data, tr_mask, va_mask, te_mask,
            fold_seed=seed + fold_i - 1, device=device, cfg=cfg,
            groups=groups if use_group_cv else None,
        )
        oof_probs[test_idx] = res["test_probs"]

        # 无监督正交 Procrustes 对齐：将各折独立训练的隐层坐标系正交旋转至第 1 折统一坐标系（不使用任何标签、严格保距）
        pen_all = res["pen_all"]
        pen_c = (pen_all - pen_all.mean(0, keepdims=True)) / (pen_all.std(0, keepdims=True) + 1e-6)
        if ref_pen_centered is None:
            ref_pen_centered = pen_c.copy()
            oof_pen_aligned = np.zeros_like(pen_c, dtype=np.float32)
            pen_te_aligned = pen_c[test_idx]
        else:
            q_mat, _ = orthogonal_procrustes(pen_c, ref_pen_centered)
            pen_te_aligned = (pen_c[test_idx] @ q_mat).astype(np.float32)
        oof_pen_aligned[test_idx] = pen_te_aligned
        if res["k_scores_all"] is not None:
            ks_all = res["k_scores_all"]
            ks_c = (ks_all - ks_all.mean(0, keepdims=True)) / (ks_all.std(0, keepdims=True) + 1e-6)
            oof_ks[test_idx] = ks_c[test_idx]
        else:
            has_ks = False

        m = res["metrics"]
        fm = {
            "fold": fold_i,
            "n_train": int(tr_mask.sum()), "n_val": int(va_mask.sum()), "n_test": int(te_mask.sum()),
            "metrics": m,
            "kernel_config": res["kernel_config"],
            "elapsed_s": round(perf_counter() - t0, 2),
        }
        fold_metrics.append(fm)
        if m["accuracy"] > best_fold_acc:
            best_fold_acc = m["accuracy"]
            best_fold_idx = fold_i
            best_fold_test_idx = test_idx.copy()
            best_fold_test_feat = res["test_learned_feat"].copy()
            best_ckpt = res["checkpoint"]

        print(
            f"  [{ds_name}] Fold {fold_i}/{n_folds} ({fm['elapsed_s']:4.1f}s) | "
            f"MM-SET-WASSA Acc={m['accuracy']*100:6.2f}% F1={m['macro_f1']:.4f} "
            f"({m['correct']}/{m['n']})",
            flush=True,
        )

    if cfg["SAVE_BEST_FOLD_CKPT"] and best_ckpt is not None:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_ckpt, ckpt_dir / f"mm_set_wassa_{ds_name}_best_fold.pt")

    # 汇总五折均值 ± 标准差与全量 OOF 混淆矩阵
    accs = [fm["metrics"]["accuracy"] * 100.0 for fm in fold_metrics]
    f1s = [fm["metrics"]["macro_f1"] for fm in fold_metrics]
    precs = [fm["metrics"]["macro_precision"] for fm in fold_metrics]
    recs = [fm["metrics"]["macro_recall"] for fm in fold_metrics]
    summary = {
        "acc_mean_pct": float(np.mean(accs)), "acc_std_pct": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "precision_mean": float(np.mean(precs)), "recall_mean": float(np.mean(recs)),
        "fold_accs_pct": accs, "fold_f1s": f1s,
    }

    oof_pred = oof_probs.argmax(1)
    oof_cm = confusion_matrix(labels, oof_pred, labels=list(range(n_cls)))
    oof_acc = float(accuracy_score(labels, oof_pred))
    oof_f1 = float(f1_score(labels, oof_pred, labels=list(range(n_cls)), average="macro", zero_division=0))

    # 组装用于 t-SNE / PCA 的统一单空间特征：
    # 大样本数据集（单测试折 >= 150）直接取最佳折严格测试集单空间特征；小样本数据集取 Procrustes 正交对齐后的全量 OOF 特征
    if has_ks:
        oof_feats = np.concatenate((
            oof_pen_aligned / np.sqrt(oof_pen_aligned.shape[1]),
            1.6 * oof_ks / np.sqrt(oof_ks.shape[1]),
        ), axis=1).astype(np.float32)
    else:
        oof_feats = oof_pen_aligned.astype(np.float32)

    min_single = int(cfg.get("TSNE_SINGLE_FOLD_MIN_TEST", 150))
    if best_fold_test_idx is not None and len(best_fold_test_idx) >= min_single:
        vis_idx = best_fold_test_idx
        vis_feats = best_fold_test_feat
        vis_mode = f"Best-Fold (Fold {best_fold_idx}, n={len(vis_idx)})"
    else:
        vis_idx = np.arange(n_samples, dtype=np.int64)
        vis_feats = oof_feats
        vis_mode = f"5-Fold OOF (n={n_samples})"

    print(
        f"  >>> [{ds_name}] {n_folds} 折汇总 | "
        f"MM-SET-WASSA: {summary['acc_mean_pct']:.2f}% ± {summary['acc_std_pct']:.2f}% "
        f"(F1={summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}) | OOF={oof_acc*100:.2f}%",
        flush=True,
    )

    return {
        "dataset": ds_name,
        "n_records": int(n_samples),
        "n_classes": int(n_cls),
        "classes": list(classes),
        "short_classes": [LABEL_DISPLAY_CN.get(c, c) for c in classes],
        "n_folds": n_folds,
        "best_fold": int(best_fold_idx),
        "summary": summary,
        "oof_accuracy": oof_acc,
        "oof_macro_f1": oof_f1,
        "oof_confusion": oof_cm.tolist(),
        "folds": fold_metrics,
        "_vis_idx": vis_idx,
        "_vis_feats": vis_feats,
        "_vis_mode": vis_mode,
    }


# ==============================================================================
# 八、论文级可视化与三线表 Markdown 汇总输出
# ==============================================================================

def _setup_mpl():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun", "Microsoft YaHei", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _draw_cm(ax, cm: np.ndarray, labels: list[str], title: str):
    n = len(labels)
    compact = n > 5
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title(title, fontsize=9.6, fontweight="bold", pad=6)
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=32 if compact else 15, ha="right", fontsize=7.6 if compact else 8.8)
    ax.set_yticklabels(labels, fontsize=7.6 if compact else 8.8)
    ax.set_xlabel("预测类别 (Predicted)", fontsize=8.8)
    ax.set_ylabel("真实类别 (True)", fontsize=8.8)
    ax.tick_params(top=False, right=False)
    for i in range(n):
        for j in range(n):
            val, pct = cm[i, j], cm_pct[i, j]
            col = "#FFFFFF" if pct > 55 else "#111111"
            txt = (f"{val}\n{pct:.0f}%" if val > 0 else "0") if compact else (f"{val}\n({pct:.1f}%)" if val > 0 else "0")
            ax.text(j, i, txt, ha="center", va="center", color=col,
                    fontsize=6.2 if compact else 8.0, fontweight="bold" if val > 0 else "normal")
    cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.set_label("Recall (%)", fontsize=7.8)


def _draw_ellipse(ax, pts: np.ndarray, color: str):
    if len(pts) < 4:
        return
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    ax.add_patch(Ellipse(xy=pts.mean(0), width=3.0 * np.sqrt(vals[0]), height=3.0 * np.sqrt(vals[1]),
                         angle=theta, facecolor=color, alpha=0.10, edgecolor=color, lw=0.9, ls="--", zorder=1))


def save_all_visualizations(all_results: dict[str, dict[str, Any]], raw_datasets: dict[str, dict[str, Any]],
                            fig_dir: Path, dpi: int = 300):
    _setup_mpl()
    fig_dir.mkdir(parents=True, exist_ok=True)
    ds_names = list(all_results.keys())
    palette = ["#3B4CC0", "#E63946", "#2A9D8F", "#F4A261", "#8E44AD", "#D4AC0D", "#00A8B5", "#E76F51", "#264653", "#27AE60"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]

    # 1. 每个数据集单独输出 OOF 混淆矩阵 + t-SNE & PCA 对比图
    for ds in ds_names:
        res = all_results[ds]
        cm = np.asarray(res["oof_confusion"], dtype=int)
        labels_cn = res["short_classes"]
        n_cls = len(labels_cn)

        fig, ax = plt.subplots(figsize=(6.4 if n_cls > 5 else 5.2, 5.8 if n_cls > 5 else 4.8), dpi=dpi)
        _draw_cm(
            ax, cm, labels_cn,
            f"MM-SET-WASSA | {ds} ({n_cls}-Class) 5-Fold OOF\n"
            f"5-Fold Acc = {res['summary']['acc_mean_pct']:.2f}% ± {res['summary']['acc_std_pct']:.2f}%, "
            f"F1 = {res['summary']['f1_mean']:.4f}",
        )
        fig.savefig(fig_dir / f"cm_5fold_{ds}.png", dpi=dpi)
        plt.close(fig)

        # t-SNE & PCA（统一单空间特征：大样本采用最佳折严格测试集，小样本采用 Procrustes 正交对齐后的全量 OOF）
        dd = raw_datasets[ds]
        vis_idx = res.get("_vis_idx", np.arange(len(dd["labels"]), dtype=np.int64))
        vis_mode = res.get("_vis_mode", f"5-Fold OOF (n={len(vis_idx)})")
        mask = dd["channel_mask"][vis_idx]
        raw_parts = [
            ((dd["views"][j][vis_idx] * mask[:, :, None, None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)[:, :, None]).reshape(len(mask), -1)
            for j in range(4)
        ]
        raw_x = np.concatenate(raw_parts, axis=1).astype(np.float32)
        raw_x = (raw_x - raw_x.mean(0, keepdims=True)) / (raw_x.std(0, keepdims=True) + 1e-6)
        lrn_x = res["_vis_feats"]
        y = dd["labels"][vis_idx]

        perp = min(30, max(5, (len(y) - 1) // 3))
        ts_raw = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42).fit_transform(raw_x)
        ts_lrn = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42).fit_transform(lrn_x)
        pca_lrn = PCA(n_components=min(2, lrn_x.shape[1]), random_state=42)
        p_2d = pca_lrn.fit_transform(lrn_x)

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=dpi, gridspec_kw={"wspace": 0.26})
        for ax_i, (pts, title, xlab, ylab, draw_ell) in enumerate((
            (ts_raw, f"(a) {ds} 原始多模态输入 t-SNE", "t-SNE 1", "t-SNE 2", False),
            (ts_lrn, f"(b) {ds} MM-SET-WASSA {vis_mode} t-SNE", "t-SNE 1", "t-SNE 2", False),
            (p_2d, f"(c) {ds} MM-SET-WASSA PCA (PC1+2={pca_lrn.explained_variance_ratio_.sum()*100:.1f}%)",
             f"PC1 ({pca_lrn.explained_variance_ratio_[0]*100:.1f}%)",
             f"PC2 ({pca_lrn.explained_variance_ratio_[1]*100:.1f}%)", True),
        )):
            ax = axes[ax_i]
            dot_s = 14 if len(y) > 400 else 22
            dot_a = 0.80 if len(y) > 400 else 0.88
            for ci, cname in enumerate(labels_cn):
                m = y == ci
                col, mk = palette[ci % len(palette)], markers[ci % len(markers)]
                if draw_ell:
                    _draw_ellipse(ax, pts[m], col)
                ax.scatter(pts[m, 0], pts[m, 1], s=dot_s, alpha=dot_a, color=col, marker=mk,
                           edgecolors="#111111", linewidths=0.25 if len(y) > 400 else 0.3, label=cname, zorder=3)
            ax.set_title(title, fontsize=9.6, fontweight="bold")
            ax.set_xlabel(xlab, fontsize=8.8)
            ax.set_ylabel(ylab, fontsize=8.8)
            ax.grid(True, ls=":", lw=0.45, color="#CCCCCC")
            ax.legend(loc="best", fontsize=6.6 if n_cls > 5 else 7.4, ncol=2 if n_cls > 5 else 1, framealpha=0.9)
        fig.suptitle(f"MM-SET-WASSA | {ds} 数据集单空间测试特征流形（t-SNE & PCA）可视化", fontsize=12.4, fontweight="bold", y=1.02)
        fig.savefig(fig_dir / f"tsne_pca_5fold_{ds}.png", dpi=dpi)
        plt.close(fig)

    # 2. 全部数据集五折交叉验证准确率 & Macro-F1 箱线图总览
    box_w = max(11.6, 2.30 * len(ds_names))
    fig, axes = plt.subplots(1, 2, figsize=(box_w, 4.8), dpi=dpi, gridspec_kw={"wspace": 0.22})
    pos = np.arange(1, len(ds_names) + 1)
    rng = np.random.default_rng(7)
    for ax, (field, title, ylabel, mult) in zip(axes, [
        ("fold_accs_pct", "(a) 各数据集五折交叉验证准确率分布", "5-Fold Accuracy (%)", 1.0),
        ("fold_f1s", "(b) 各数据集五折交叉验证 Macro-F1 分布", "5-Fold Macro-F1", 1.0),
    ]):
        vals = [[v * mult for v in all_results[ds]["summary"][field]] for ds in ds_names]
        ax.grid(axis="y", ls="--", lw=0.5, color="#CCCCCC", zorder=0)
        bp = ax.boxplot(vals, positions=pos, widths=0.46, patch_artist=True, showfliers=False, zorder=2,
                        medianprops={"color": "#111111", "linewidth": 1.4})
        for i, (box, v) in enumerate(zip(bp["boxes"], vals), 1):
            col = palette[(i - 1) % len(palette)]
            box.set_facecolor(col)
            box.set_alpha(0.72)
            box.set_edgecolor("#111111")
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.10, 0.10, len(v)), v, s=24,
                       color="#FFFFFF", edgecolors="#111111", linewidths=0.8, zorder=3)
            mean_v = float(np.mean(v))
            ax.text(i, (101.2 if field == "fold_accs_pct" else 1.012),
                    f"{mean_v:.2f}%" if field == "fold_accs_pct" else f"{mean_v:.4f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        low = min(min(v) for v in vals)
        ax.set_ylim(max(0, low - (6.0 if field == "fold_accs_pct" else 0.06)),
                    106.5 if field == "fold_accs_pct" else 1.065)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{ds}\n(K={all_results[ds]['n_classes']}, n={all_results[ds]['n_records']})" for ds in ds_names], fontsize=8.4)
        ax.set_ylabel(ylabel, fontsize=9.4)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=10)
        ax.tick_params(labelsize=8.4, top=True, right=True)
    fig.suptitle("MM-SET-WASSA 多数据集五折交叉验证（5-Fold CV）稳定性箱线图", fontsize=12.6, fontweight="bold", y=1.02)
    fig.savefig(fig_dir / "summary_5fold_boxplot.png", dpi=dpi)
    plt.close(fig)


def write_markdown_summary(all_results: dict[str, dict[str, Any]], out_path: Path):
    lines = [
        "# MM-SET-WASSA 多数据集五折交叉验证（5-Fold CV）三线表汇总\n",
        "| 数据集 | 类别数 $K$ | 独立单元数 $n$ | **MM-SET-WASSA 五折准确率 (%)** | **五折 Macro-F1** | 五折 Precision | 五折 Recall | OOF 总体准确率 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds, r in all_results.items():
        s = r["summary"]
        lines.append(
            f"| **{ds}** | {r['n_classes']} | {r['n_records']} | "
            f"**{s['acc_mean_pct']:.2f} ± {s['acc_std_pct']:.2f}** | "
            f"**{s['f1_mean']:.4f} ± {s['f1_std']:.4f}** | "
            f"{s['precision_mean']:.4f} | {s['recall_mean']:.4f} | {r['oof_accuracy']*100:.2f} |"
        )
    lines.append("\n## 逐折明细（MM-SET-WASSA Accuracy %）\n")
    lines.append("| 数据集 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± Std |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds, r in all_results.items():
        s = r["summary"]
        fvals = " | ".join(f"{v:.2f}" for v in s["fold_accs_pct"])
        lines.append(f"| **{ds}** | {fvals} | **{s['acc_mean_pct']:.2f} ± {s['acc_std_pct']:.2f}** |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# 八-B、诊断文本生成 + 轴承知识库检索与多轮对话引擎（接入已训练 MM-SET-WASSA 权重）
# ==============================================================================

CORE_VERSION = "2.4.0-en-0p1s"

LABEL_DISPLAY_EN = {
    "healthy": "Healthy", "inner": "Inner Race Fault", "outer": "Outer Race Fault",
    "ball": "Rolling Element Fault", "combined": "Compound Fault",
    "健康": "Healthy", "内圈故障": "Inner Race Fault", "外圈故障": "Outer Race Fault",
    "H": "Healthy", "I": "Severe Inner Race", "O": "Severe Outer Race",
    "B": "Severe Ball Fault", "C": "Severe Compound",
    "0.5X_I": "Moderate Inner Race", "0.5X_O": "Moderate Outer Race",
    "0.5X_B": "Moderate Ball Fault", "0.5X_C": "Moderate Compound",
    "NC": "Normal (NC)", "IF0.2": "Inner Fault 0.2 mm", "IF0.4": "Inner Fault 0.4 mm", "IF0.6": "Inner Fault 0.6 mm",
    "OF0.2": "Outer Fault 0.2 mm", "OF0.4": "Outer Fault 0.4 mm", "OF0.6": "Outer Fault 0.6 mm",
    "RF0.2": "Ball Fault 0.2 mm", "RF0.4": "Ball Fault 0.4 mm", "RF0.6": "Ball Fault 0.6 mm",
    "Healthy": "Healthy",
    "Unbalance_3g": "Rotor Unbalance (3g)", "Unbalance_5g": "Rotor Unbalance (5g)",
    "Bolt_A_50": "Bolt A Loose 50%", "Bolt_A_100": "Bolt A Loose 100%",
    "Bolt_B_50": "Bolt B Loose 50%", "Bolt_B_100": "Bolt B Loose 100%",
    "Coupler_wear": "Coupler Wear",
}


def get_english_label(raw_label: str) -> str:
    return LABEL_DISPLAY_EN.get(str(raw_label), str(raw_label))


LABEL_CODE_EN = {
    "健康": "H",
    "内圈故障": "IF",
    "外圈故障": "OF",
}


def get_label_code(raw_label: str) -> str:
    s = str(raw_label)
    if s in LABEL_CODE_EN:
        return LABEL_CODE_EN[s]
    return re.sub(r"[\u4e00-\u9fff]+", "", s).strip() or get_english_label(s)


INTENT_ROUTES: tuple[tuple[str, str], ...] = (
    ("compare", r"compare|comparison|previous|last|other|versus|vs|对比|比较|上一"),
    ("maintenance", r"maint|repair|advice|recommend|action|shutdown|rul|life|limit|caveat|risk|safe|severity|建议|维修|边界|寿命|限制"),
    ("mechanism", r"mechanism|principle|physics|formula|bpfi|bpfo|bsf|ftf|sideband|literature|paper|reference|citation|knowledge|why.*occur|原理|机理|文献|知识|公式"),
    ("conditions", r"condition|rpm|speed|sampling|rate|window|channel|parameter|config|setup|采样|转速|通道|参数|条件"),
    ("evidence", r"evidence|why|basis|peak|kurtosis|rms|crest|set|fft|envelope|feature|how.*judge|依据|谱峰|证据|特征|峭度"),
    ("status", r"status|result|state|health|fault|summary|diagnos|report|conclusion|状态|结果|诊断|结论"),
)


def classify_question_intent(question: str) -> str:
    q = (question or "").strip()
    for topic, pat in INTENT_ROUTES:
        if re.search(pat, q, re.I):
            return topic
    return "status"


def infer_fault_family_and_severity(raw_label: str) -> tuple[str, str]:
    """Map any fine-grained label across all 7 datasets to canonical fault family and English severity tag."""
    lb = str(raw_label).strip()
    low = lb.lower()
    severity = ""
    if lb.startswith("0.5X_"):
        severity = "Moderate severity (0.5×)"
    elif lb in ("I", "O", "B", "C"):
        severity = "Severe damage (1.0×)"
    elif re.search(r"0\.[246]", lb):
        mm_val = re.search(r"(0\.[246])", lb).group(1)
        severity = f"Crack size {mm_val} mm"
    elif "100" in lb:
        severity = "100% full looseness"
    elif "50" in lb:
        severity = "50% partial looseness"
    elif "5g" in low:
        severity = "5 g unbalance level"
    elif "3g" in low:
        severity = "3 g unbalance level"

    if low in ("healthy", "h", "nc", "normal") or "健康" in lb:
        return "healthy", severity
    if "bolt" in low or "螺栓" in lb:
        return "bolt_looseness", severity
    if "coupler" in low or "联轴" in lb:
        return "coupler_wear", severity
    if "unbalance" in low or "不平衡" in lb or "失衡" in lb:
        return "unbalance", severity
    if "combined" in low or lb in ("C", "0.5X_C") or "复合" in lb:
        return "combined", severity
    if "inner" in low or lb in ("I", "0.5X_I") or lb.upper().startswith("IF") or "内圈" in lb:
        return "inner", severity
    if "outer" in low or lb in ("O", "0.5X_O") or lb.upper().startswith("OF") or "外圈" in lb:
        return "outer", severity
    if "ball" in low or lb in ("B", "0.5X_B") or lb.upper().startswith("RF") or "滚" in lb:
        return "ball", severity
    return "combined", severity


def compute_bearing_kinematics(geometry: dict[str, float], rpm: float | None = None) -> dict[str, Any]:
    """基于外圈固定运动学公式计算 BPFO / BPFI / BSF / FTF 理论阶次与频率（Hz）。"""
    z = float(geometry["Z"])
    d = float(geometry["d"])
    pitch = float(geometry["D"])
    alpha = float(geometry.get("alpha_deg", 0.0))
    ratio = d / pitch
    corr = ratio * math.cos(math.radians(alpha))
    orders = {
        "BPFO": round(0.5 * z * (1.0 - corr), 3),
        "BPFI": round(0.5 * z * (1.0 + corr), 3),
        "BSF": round((1.0 - corr ** 2) / (2.0 * ratio), 3),
        "FTF": round(0.5 * (1.0 - corr), 3),
    }
    freqs_hz = None
    if rpm is not None and rpm > 0:
        fr = float(rpm) / 60.0
        freqs_hz = {"f_r": round(fr, 2), **{k: round(v * fr, 2) for k, v in orders.items()}}
    return {"geometry": geometry, "rpm": rpm, "orders": orders, "freqs_hz": freqs_hz}


class BearingKnowledgeRetriever:
    """统一轴承故障知识库与 SQLite 学术文献检索器（零 PU 强依赖，支持离线本地检索）。"""

    def __init__(self, kb_dir: Path | str | None = None):
        self.kb_dir = Path(kb_dir) if kb_dir is not None else Path(CONFIG["KB_DIR"])
        self.kb_json_path = self.kb_dir / "bearing_knowledge.json"
        self.lit_db_path = self.kb_dir / "bearing_literature.sqlite3"
        self.kb = (json.loads(self.kb_json_path.read_text(encoding="utf-8"))
                   if self.kb_json_path.is_file() else {"rules": {}, "fault_families": {}, "dataset_profiles": {}})

    def search_literature(self, *, keywords: list[str] | None = None,
                          rule_ids: list[str] | None = None, limit: int = 3) -> list[dict[str, Any]]:
        """从本地 bearing_literature.sqlite3 检索最相关的同行评审文献条目（自动过滤 PU/Paderborn 专用条目）。"""
        if not self.lit_db_path.is_file():
            return []
        hits: dict[str, tuple[int, dict[str, Any]]] = {}

        def _is_clean(rec: dict[str, Any]) -> bool:
            blob = f"{rec['statement']} {rec['source_title']}".lower()
            return ("paderborn" not in blob) and ("lessmeier" not in blob)

        uri = self.lit_db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            # 1. 按规则 ID 精准关联检索（物理机理条目优先）
            for rid in (rule_ids or []):
                rows = db.execute(
                    """
                    SELECT e.id, e.kind, e.statement, e.conditions_json, e.limitations_json,
                           e.locator, e.evidence_url, s.title AS source_title, s.venue, s.year, s.doi
                    FROM entries e
                    JOIN sources s ON s.id = e.source_id
                    JOIN rule_links r ON r.entry_id = e.id
                    WHERE r.rule_id = ?
                    ORDER BY e.id
                    """,
                    (rid.upper(),),
                ).fetchall()
                for row in rows:
                    rec = self._format_lit_row(row)
                    if not _is_clean(rec):
                        continue
                    bonus = 2 if rec["id"].startswith("PHY-") else 0
                    prev_sc = hits[rec["id"]][0] if rec["id"] in hits else 0
                    hits[rec["id"]] = (prev_sc + 5 + bonus, rec)

            # 2. 按中文/英文关键词匹配标签与正文（补充覆盖）
            for kw in (keywords or []):
                k = kw.strip().casefold()
                if not k:
                    continue
                rows = db.execute(
                    """
                    SELECT e.id, e.kind, e.statement, e.conditions_json, e.limitations_json,
                           e.locator, e.evidence_url, s.title AS source_title, s.venue, s.year, s.doi
                    FROM entries e
                    JOIN sources s ON s.id = e.source_id
                    WHERE instr(lower(e.statement), ?) > 0
                       OR instr(lower(s.title), ?) > 0
                       OR EXISTS (SELECT 1 FROM entry_tags t WHERE t.entry_id = e.id AND instr(lower(t.tag), ?) > 0)
                    ORDER BY e.id LIMIT 12
                    """,
                    (k, k, k),
                ).fetchall()
                for row in rows:
                    rec = self._format_lit_row(row)
                    if not _is_clean(rec):
                        continue
                    bonus = 2 if rec["id"].startswith("PHY-") else 0
                    prev_sc = hits[rec["id"]][0] if rec["id"] in hits else 0
                    hits[rec["id"]] = (prev_sc + 2 + bonus, rec)

        ranked = sorted(hits.values(), key=lambda x: (-x[0], x[1]["id"]))
        return [rec for _, rec in ranked[:limit]]

    def _format_lit_row(self, row: sqlite3.Row) -> dict[str, Any]:
        lit_en_map = self.kb.get("literature_en", {})
        eid = row["id"]
        stmt_en = lit_en_map.get(eid)
        raw_loc = str(row["locator"] or "")
        clean_loc = raw_loc.replace("（出版商节选）", " (Publisher excerpt)").replace("出版商节选", "Publisher excerpt")
        clean_loc = re.sub(r"[\u4e00-\u9fff]+", "", clean_loc).strip(" ()（）;,")
        conds = [c for c in json.loads(row["conditions_json"]) if not re.search(r"[\u4e00-\u9fff]", str(c))]
        lims = [l for l in json.loads(row["limitations_json"]) if not re.search(r"[\u4e00-\u9fff]", str(l))]
        return {
            "id": eid,
            "kind": row["kind"],
            "statement": stmt_en if stmt_en else row["statement"],
            "has_en": bool(stmt_en),
            "conditions": conds,
            "limitations": lims,
            "source_title": row["source_title"],
            "venue": row["venue"],
            "year": row["year"],
            "locator": clean_loc or "Abstract / Main text",
            "doi": row["doi"],
            "url": row["evidence_url"],
        }

    def retrieve_for_diagnosis(self, dataset: str, raw_label: str, *, question: str = "",
                               rpm: float | None = None, geometry: dict[str, float] | None = None,
                               top_k_lit: int = 3) -> dict[str, Any]:
        """Retrieve English fault rules, theoretical bearing kinematics, and peer-reviewed literature entries."""
        family_key, severity = infer_fault_family_and_severity(raw_label)
        fam = self.kb.get("fault_families", {}).get(family_key, {})
        rule_ids = list(fam.get("rule_ids", ["K07"]))
        rules_map = self.kb.get("rules", {})
        matched_rules = [rules_map[r] for r in rule_ids if r in rules_map]

        kws = list(fam.get("kb_keywords", []))
        kw_map = {
            "bpfi": "BPFI", "bpfo": "BPFO", "bsf": "BSF", "ftf": "FTF",
            "envelope": "包络谱", "sideband": "边带", "order": "阶次",
            "slip": "滑移", "kurtosis": "峭度", "cwru": "CWRU", "ottawa": "Ottawa",
        }
        q_low = (question or "").lower()
        for en_k, db_k in kw_map.items():
            if en_k in q_low or en_k in (dataset or "").lower():
                if db_k not in kws:
                    kws.append(db_k)

        raw_lits = self.search_literature(keywords=kws, rule_ids=rule_ids, limit=max(top_k_lit * 3, 9))
        lit_entries = [l for l in raw_lits if l.get("has_en")][:top_k_lit]

        ds_prof = self.kb.get("dataset_profiles", {}).get(dataset, {})
        eff_geom = geometry if geometry is not None else ds_prof.get("geometry")
        kinematics = compute_bearing_kinematics(eff_geom, rpm=rpm) if eff_geom is not None else None

        return {
            "family_key": family_key,
            "family_en": fam.get("en_name", get_english_label(raw_label)),
            "family_cn": fam.get("en_name", get_english_label(raw_label)),
            "severity": severity,
            "dataset_profile": ds_prof,
            "mechanism": fam.get("mechanism", ""),
            "verification": fam.get("verification", ""),
            "maintenance": fam.get("maintenance", ""),
            "rules": matched_rules,
            "kinematics": kinematics,
            "literature": lit_entries,
        }


class DiagnosticSessionStore:
    """SQLite 多轮诊断会话持久化存储（支持单案例追问与跨案例对比）。"""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS diag_cases (
                    id TEXT PRIMARY KEY, session TEXT NOT NULL, record TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS diag_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL,
                    case_id TEXT NOT NULL, question TEXT NOT NULL, topic TEXT NOT NULL, answer TEXT NOT NULL
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.db_path, timeout=10)

    def add_case(self, session: str, record: dict[str, Any]) -> str:
        cid = uuid.uuid4().hex[:10]
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO diag_cases VALUES (?, ?, ?)",
                         (cid, session, json.dumps(record, ensure_ascii=False)))
        return cid

    def get_latest_cases(self, session: str, limit: int = 2) -> list[tuple[str, dict[str, Any]]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, record FROM diag_cases WHERE session = ? ORDER BY rowid DESC LIMIT ?",
                (session, limit),
            ).fetchall()
        return [(cid, json.loads(rec)) for cid, rec in rows]

    def save_turn(self, session: str, case_id: str, question: str, topic: str, answer: str):
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO diag_turns(session, case_id, question, topic, answer) VALUES (?, ?, ?, ?, ?)",
                         (session, case_id, question, topic, answer))


class MMSetWASSADiagnosticEngine:
    """
    MM-SET-WASSA 完整推理引擎：
      信号输入 -> 5 视图 SET/FFT/Hilbert/冲击/幅值提取 -> MultiViewWASSA 编码 ->
      SignalTextDecoder 因果文本自回归解码 + 多块物理 RBF 核读出融合 ->
      轴承机理知识库 & SQLite 文献库检索 -> 结构化中文诊断报告生成与多轮追问。
    可直接加载已训练的 mm_set_wassa_<DATASET>_best_fold.pt，无需重训！
    """

    def __init__(self, ckpt_path: Path | str, dataset_name: str, *,
                 kb_dir: Path | str | None = None,
                 cfg: dict[str, Any] | None = None,
                 device: str = "auto"):
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {self.ckpt_path}")
        self.dataset_name = dataset_name
        self.cfg = dict(CONFIG if cfg is None else cfg)
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available())
            else ("cpu" if device == "auto" else device)
        )
        self.ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.classes = tuple(self.ckpt["classes"])
        self.vocab = dict(self.ckpt["vocab"])

        self.model = MultiViewWASSA(len(self.classes), self.cfg).to(self.device)
        self.model.load_state_dict(self.ckpt["model_state"])
        self.model.eval().requires_grad_(False)

        feat_dim = int(self.ckpt["feat_mean"].shape[0])
        self.decoder = SignalTextDecoder(self.vocab, feat_dim, self.classes, self.cfg).to(self.device)
        self.decoder.load_state_dict(self.ckpt["decoder_state"])
        self.decoder.eval().requires_grad_(False)

        self.kb = BearingKnowledgeRetriever(kb_dir=kb_dir or self.cfg.get("KB_DIR"))

    def _extract_single_sample(self, wave_arr: np.ndarray, fs: int,
                               valid_channels: list[bool] | None = None) -> dict[str, Any]:
        arr = np.asarray(wave_arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        max_ch = int(self.cfg["MAX_CHANNELS"])
        n_ch = min(arr.shape[0], max_ch)
        if valid_channels is None:
            valid_channels = [True] * n_ch
        seg = {ci: arr[ci] for ci in range(n_ch) if ci < len(valid_channels) and valid_channels[ci]}
        if not seg:
            seg = {0: arr[0]}
        task = RawUnitTask("live_input", "unknown", "live", int(fs), [seg])
        _, _, _, views, ch_mask, amp, imp = _extract_unit_features(task, self.cfg)
        eff_fs = min(int(fs), int(self.cfg["TARGET_SAMPLE_RATE"]))
        return {
            "views": [v[None] for v in views],
            "channel_mask": ch_mask[None],
            "amplitude": amp[None],
            "impulse": imp[None],
            "eff_fs": eff_fs,
            "orig_fs": int(fs),
            "n_active_channels": int(ch_mask.sum()),
        }

    def diagnose_waveform(self, wave_arr: np.ndarray, *, fs: int = 12000,
                          valid_channels: list[bool] | None = None,
                          sample_name: str = "live_signal",
                          question: str = STATUS_QUESTION,
                          rpm: float | None = None,
                          geometry: dict[str, float] | None = None,
                          top_k_lit: int = 3) -> dict[str, Any]:
        """端到端执行：多模态 SET 诊断 + 因果文本解码 + 物理证据提取 + 轴承知识库/文献检索 + 中文报告生成。"""
        sample = self._extract_single_sample(wave_arr, fs=fs, valid_channels=valid_channels)
        use_img = bool(self.cfg["USE_TFR_IMAGE"])
        views_use = sample["views"] if use_img else sample["views"][:4]
        ch_mask = sample["channel_mask"]
        amp = sample["amplitude"]
        imp = sample["impulse"]
        eff_fs = sample["eff_fs"]

        v_t = _scale_views(views_use, ch_mask, self.ckpt["scalers"], self.device)
        ch_t = torch.from_numpy(ch_mask).to(self.device)
        max_ch = int(self.cfg["MAX_CHANNELS"])
        phys_raw = np.concatenate((amp.reshape(1, max_ch, 3), imp), axis=-1).astype(np.float32)
        phys_z = np.clip((phys_raw - self.ckpt["phys_mean"]) / self.ckpt["phys_scale"], -8.0, 8.0).astype(np.float32)
        phys_z[~ch_mask] = 0.0
        phys_t = torch.from_numpy(phys_z).to(self.device)

        nat, bin_out, lat, _ = _encode_all(self.model, v_t, ch_t, phys_t)
        z_feat = np.clip((lat - self.ckpt["feat_mean"]) / self.ckpt["feat_scale"], -6.0, 6.0).astype(np.float32)
        anc = (nat - nat.mean(axis=1, keepdims=True)).astype(np.float32)
        z_t = torch.from_numpy(z_feat).to(self.device)
        a_t = torch.from_numpy(anc).to(self.device)

        cue = observation_cue([v[0] for v in views_use[:4]], ch_mask[0], eff_fs, int(self.cfg["TARGET_SAMPLE_RATE"]))
        prompt_ids = make_prompt(self.dataset_name, STATUS_QUESTION, self.vocab, evidence_cue=cue)

        # 1. Causal Transformer autoregressive token decoding
        gen_out = self.decoder.generate_diagnosis_tokens(prompt_ids, z_t, a_t, self.vocab)
        dec_probs = self.decoder.predict_probs([prompt_ids], z_t, a_t, self.vocab).cpu().numpy()

        # 2. Multi-block physical RBF kernel readout fusion
        blocks = _kernel_blocks(
            views_use, ch_mask, imp, amp,
            use_impulse=bool(self.cfg.get("USE_IMPULSE_DEMOD", True)),
            use_amp=bool(self.cfg["USE_RAW_AMPLITUDE"]),
        )
        final_probs, _ = _apply_kernel_readout(dec_probs, blocks, self.ckpt.get("readout"))
        probs_1d = final_probs[0]
        order = np.argsort(probs_1d)[::-1]
        pred_idx = int(order[0])
        pred_label = self.classes[pred_idx]
        pred_en = get_english_label(pred_label)
        pred_code = get_label_code(pred_label)
        top_probs = [
            {"label": self.classes[i], "code": get_label_code(self.classes[i]),
             "cn_name": get_english_label(self.classes[i]),
             "en_name": get_english_label(self.classes[i]),
             "prob_pct": round(float(probs_1d[i] * 100.0), 2)}
            for i in order[:min(3, len(self.classes))]
        ]

        # 3. Quantitative physical signal evidence
        freq_grid, wav_grid = _effective_grids(eff_fs, int(self.cfg["TARGET_SAMPLE_RATE"]))
        active_ch = np.flatnonzero(ch_mask[0])
        mean_v = [v[0][ch_mask[0]].mean(axis=0) for v in views_use[:4]]
        env_vals = np.expm1(mean_v[0].reshape(192, 2)[:, 0])
        fft_vals = mean_v[1].reshape(192, 2)[:, 0]
        log_b = mean_v[2].reshape(16, 4, 2)[..., 0].mean(1)
        lin_b = mean_v[3].reshape(16, 4, 2)[..., 0].mean(1)
        fft_peak_hz = float(freq_grid[int(fft_vals.argmax())])
        set_log_hz = float(wav_grid[int(log_b.argmax())])
        lin_idx = int(lin_b.argmax())
        set_lin_band = (round(lin_idx * eff_fs / 32.0, 1), round((lin_idx + 1) * eff_fs / 32.0, 1))
        ch_rms = [round(float(np.exp(amp[0, 3 * ci])), 4) for ci in active_ch]
        ch_kurt = [round(float(np.expm1(imp[0, ci, 0])), 2) for ci in active_ch]
        ch_crest = [round(float(np.expm1(imp[0, ci, 2])), 2) for ci in active_ch]

        obs_cue_en = f"Env={env_vals.mean():.2f}, FFT={fft_peak_hz:.0f} Hz, SET-Log={set_log_hz:.0f} Hz, SET-Lin={set_lin_band[0]:.0f}–{set_lin_band[1]:.0f} Hz"
        dec_state_en = get_english_label(gen_out["decoded_state"] or pred_label)
        gen_out["en_summary"] = f"<state:{dec_state_en}> (causal NLL={-gen_out['mean_logprob']:.3f})"

        evidence = {
            "obs_cue": obs_cue_en,
            "env_min": round(float(env_vals.min()), 3),
            "env_max": round(float(env_vals.max()), 3),
            "fft_peak_hz": round(fft_peak_hz, 1),
            "set_log_peak_hz": round(set_log_hz, 1),
            "set_lin_band_hz": set_lin_band,
            "ch_rms": ch_rms,
            "ch_kurtosis": ch_kurt,
            "ch_crest_factor": ch_crest,
            "eff_fs": eff_fs,
            "orig_fs": sample["orig_fs"],
            "n_active_channels": sample["n_active_channels"],
        }

        # 4. Bearing knowledge base & peer-reviewed literature retrieval
        kb_bundle = self.kb.retrieve_for_diagnosis(
            self.dataset_name, pred_label, question=question, rpm=rpm, geometry=geometry, top_k_lit=top_k_lit
        )

        # 5. Structured English diagnostic record
        record = {
            "dataset": self.dataset_name,
            "sample_name": sample_name,
            "pred_label": pred_label,
            "pred_code": pred_code,
            "pred_en": pred_en,
            "pred_cn": pred_en,
            "confidence_pct": round(float(probs_1d[pred_idx] * 100.0), 2),
            "top_probs": top_probs,
            "decoder_generated": gen_out,
            "evidence": evidence,
            "knowledge": kb_bundle,
        }
        record["report_text"] = self.render_report(record)
        return record

    def diagnose_npy_file(self, npy_path: Path | str, *, fs: int | None = None,
                          question: str = STATUS_QUESTION, rpm: float | None = None,
                          geometry: dict[str, float] | None = None, top_k_lit: int = 3) -> dict[str, Any]:
        """直接读取 .npy 振动样本（自动匹配同级 metadata.json 中的采样率与有效通道掩码）执行完整诊断与报告生成。"""
        p = Path(npy_path)
        arr = np.load(p, allow_pickle=False)
        valid_ch = None
        meta_path = p.parent.parent / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if fs is None:
                fs = int(meta.get("sample_rate_hz", 12000))
            rel = f"{p.parent.name}/{p.name}"
            for s in meta.get("samples", []):
                if s.get("rel_path") == rel:
                    valid_ch = s.get("valid_channels")
                    break
        if fs is None:
            fs = int(self.kb.kb.get("dataset_profiles", {}).get(self.dataset_name, {}).get("default_fs", 12000))
        return self.diagnose_waveform(
            arr, fs=fs, valid_channels=valid_ch, sample_name=f"{self.dataset_name}/{p.parent.name}/{p.name}",
            question=question, rpm=rpm, geometry=geometry, top_k_lit=top_k_lit,
        )

    @staticmethod
    def render_report(record: dict[str, Any]) -> str:
        """Render concise English diagnostic report grounded in physical evidence and retrieved literature."""
        ev = record["evidence"]
        kb = record["knowledge"]
        gen = record["decoder_generated"]
        top_str = ", ".join(f"{t['en_name']} ({t['prob_pct']:.2f}%)" for t in record["top_probs"])
        sev_str = f" ({kb['severity']})" if kb.get("severity") else ""
        lines = [
            f"[MM-SET-WASSA Diagnosis | {record['sample_name']}]",
            f"1. Conclusion: {record['pred_en']}{sev_str}, confidence {record['confidence_pct']:.2f}% (Top-3: {top_str}).",
            f"   Causal Decoder: {gen.get('en_summary', '')} | Obs Cue: {ev['obs_cue']}.",
            f"2. Physical Evidence: {ev['n_active_channels']} ch @ {ev['eff_fs']:,} Hz; Hilbert Env {ev['env_min']}–{ev['env_max']}; "
            f"FFT peak {ev['fft_peak_hz']} Hz; SET-Log peak {ev['set_log_peak_hz']} Hz; SET-Lin band {ev['set_lin_band_hz'][0]}–{ev['set_lin_band_hz'][1]} Hz; "
            f"RMS={ev['ch_rms']}, Kurtosis={ev['ch_kurtosis']}, Crest={ev['ch_crest_factor']}.",
        ]
        if kb.get("mechanism"):
            lines.append(f"3. Mechanism ({kb['family_en']}): {kb['mechanism']}")
        if kb.get("literature"):
            lines.append("4. Retrieved Literature:")
            for idx, lit in enumerate(kb["literature"], 1):
                lines.append(f"   ({idx}) [{lit['id']}] {lit['statement']} — {lit['source_title']} ({lit['year']})")
        if kb.get("maintenance"):
            lines.append(f"5. Action: {kb['maintenance']}")
        return "\n".join(lines)

    def answer_followup(self, record: dict[str, Any], question: str, *,
                        prev_record: dict[str, Any] | None = None) -> str:
        """Route user follow-up questions to concise English grounded answers using live KB retrieval."""
        topic = classify_question_intent(question)
        ev = record["evidence"]
        kb = self.kb.retrieve_for_diagnosis(
            record["dataset"], record["pred_label"], question=question,
            rpm=record["knowledge"]["kinematics"]["rpm"] if record["knowledge"].get("kinematics") else None,
            top_k_lit=2,
        )
        if topic == "evidence":
            return (
                f"**Physical Evidence ({record['pred_en']}, {record['confidence_pct']:.2f}%):** "
                f"SET log-band peaks at **{ev['set_log_peak_hz']} Hz** (linear resonance band **{ev['set_lin_band_hz'][0]}–{ev['set_lin_band_hz'][1]} Hz**), "
                f"FFT peaks at **{ev['fft_peak_hz']} Hz**, Hilbert envelope spans **{ev['env_min']}–{ev['env_max']}**, "
                f"with channel RMS=`{ev['ch_rms']}`, kurtosis=`{ev['ch_kurtosis']}`, and crest factor=`{ev['ch_crest_factor']}` — "
                f"corroborated jointly by the 2D SET CNN branch and multi-block RBF kernel readout."
            )
        if topic == "mechanism":
            rule_desc = "; ".join(f"**[{r['id']}] {r['title']}** (`{r['kinematic_formula']}`)" for r in kb["rules"][:2])
            lit_desc = " ".join(f"**[{l['id']}]** {l['statement']} (*{l['source_title']}*, {l['year']})." for l in kb["literature"][:2])
            return f"**Mechanism & Literature:** {kb['mechanism']} **Rules:** {rule_desc}. **References:** {lit_desc}"
        if topic == "conditions":
            prof = kb.get("dataset_profile", {}).get("desc", record["dataset"])
            return (
                f"**Acquisition & Analysis Setup:** {prof}; sample `{record['sample_name']}`, "
                f"original Fs={ev['orig_fs']:,} Hz → analysis Fs={ev['eff_fs']:,} Hz, {ev['n_active_channels']} active channel(s), "
                f"window={self.cfg['WINDOW_SECONDS']} s, SET map={self.cfg['SET_MAP_SHAPE'][0]}×{self.cfg['SET_MAP_SHAPE'][1]}."
            )
        if topic == "maintenance":
            caveats = " ".join(r["caveat"] for r in kb["rules"][:2] if r.get("caveat"))
            return (
                f"**Verification & Maintenance:** {kb['verification']} {kb['maintenance']} "
                f"**Scope / Caveats:** {caveats} *(Single-window classification does not estimate RUL.)*"
            )
        if topic == "compare":
            if prev_record is None:
                return f"**Comparison:** Only one record diagnosed in this session (`{record['sample_name']}` → **{record['pred_en']}**, {record['confidence_pct']:.2f}%). Upload a second file to compare."
            return (
                f"**Cross-Record Comparison:** Current `{record['sample_name']}` → **{record['pred_en']}** ({record['confidence_pct']:.2f}%, SET peak {ev['set_log_peak_hz']} Hz, kurtosis `{ev['ch_kurtosis']}`) "
                f"vs. Previous `{prev_record['sample_name']}` → **{prev_record['pred_en']}** ({prev_record['confidence_pct']:.2f}%, SET peak {prev_record['evidence']['set_log_peak_hz']} Hz, kurtosis `{prev_record['evidence']['ch_kurtosis']}`)."
            )
        return (
            f"**Summary:** Classified as **{record['pred_en']}** ({record['confidence_pct']:.2f}%). "
            f"SET dominant peak at {ev['set_log_peak_hz']} Hz, FFT peak at {ev['fft_peak_hz']} Hz. {kb['maintenance']}"
        )


# ==============================================================================
# 九、主程序入口（支持训练评估、以及 --diagnose 诊断文本生成 + 知识库检索）
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="MM-SET-WASSA 统一单文件多数据集五折交叉验证与知识库文本诊断主程序")
    parser.add_argument("--datasets", nargs="+", default=None, help="指定运行的数据集名称列表（默认使用 CONFIG['ACTIVE_DATASETS']）")
    parser.add_argument("--folds", type=int, default=None, help="覆盖交叉验证折数（默认 5）")
    parser.add_argument("--enc-epochs", type=int, default=None, help="覆盖编码器最大训练轮数")
    parser.add_argument("--out-dir", type=str, default=None, help="覆盖输出目录")
    parser.add_argument("--no-figures", action="store_true", help="跳过出图")
    # 诊断文本生成 + 知识库检索推理模式
    parser.add_argument("--diagnose", action="store_true", help="启动已训练权重推理模式（输出因果文本诊断报告 + 轴承知识库检索）")
    parser.add_argument("--ckpt", type=str, default=None, help="已训练模型权重路径 (.pt)")
    parser.add_argument("--dataset", type=str, default="CWRU", help="诊断模式对应数据集名称 (HIT/CWRU/HUB/Simulation/SDUST/Ottawa/UPATRAS)")
    parser.add_argument("--input", type=str, default=None, help="待诊断振动样本路径 (.npy)")
    parser.add_argument("--question", type=str, default=STATUS_QUESTION, help="用户诊断提问")
    parser.add_argument("--rpm", type=float, default=None, help="可选实测轴转速 (RPM)，用于计算理论 BPFO/BPFI/BSF/FTF 频率")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = dict(CONFIG)
    if args.diagnose:
        if not args.ckpt or not args.input:
            raise SystemExit("诊断模式需要同时指定 --ckpt <权重.pt> 与 --input <样本.npy>")
        engine = MMSetWASSADiagnosticEngine(args.ckpt, args.dataset, kb_dir=cfg["KB_DIR"], cfg=cfg)
        rec = engine.diagnose_npy_file(args.input, question=args.question, rpm=args.rpm)
        print(rec["report_text"])
        return
    if args.datasets is not None:
        cfg["ACTIVE_DATASETS"] = args.datasets
    if args.folds is not None:
        cfg["N_FOLDS"] = args.folds
    if args.enc_epochs is not None:
        cfg["ENC_MAX_EPOCHS"] = args.enc_epochs
    if args.out_dir is not None:
        cfg["OUT_DIR"] = args.out_dir
    if args.no_figures:
        cfg["SAVE_FIGURES"] = False

    dev_str = cfg["DEVICE"]
    device = torch.device("cuda" if (dev_str == "auto" and torch.cuda.is_available()) else ("cpu" if dev_str == "auto" else dev_str))
    out_dir = Path(cfg["OUT_DIR"])
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== MM-SET-WASSA 统一五折交叉验证启动 | Device={device} | Datasets={cfg['ACTIVE_DATASETS']} ===", flush=True)
    t_total = perf_counter()

    raw_datasets: dict[str, dict[str, Any]] = {}
    all_results: dict[str, dict[str, Any]] = {}

    for ds_name in cfg["ACTIVE_DATASETS"]:
        if ds_name not in cfg["DATASET_REGISTRY"]:
            raise KeyError(f"数据集 '{ds_name}' 未在 CONFIG['DATASET_REGISTRY'] 中注册")
        ds_data = load_or_extract_dataset(ds_name, cfg["DATASET_REGISTRY"][ds_name], cfg, cache_dir)
        raw_datasets[ds_name] = ds_data
        all_results[ds_name] = run_dataset_5fold_cv(ds_name, ds_data, device, cfg, out_dir)

    if cfg["SAVE_FIGURES"]:
        print("\n=== 正在生成五折交叉验证混淆矩阵、箱线图、t-SNE 与 PCA 高清图 ===", flush=True)
        save_all_visualizations(all_results, raw_datasets, fig_dir, dpi=int(cfg["FIG_DPI"]))

    # 保存结构化 JSON 与 Markdown 三线表汇总
    json_safe = {
        ds: {k: v for k, v in r.items() if not k.startswith("_")}
        for ds, r in all_results.items()
    }
    report_payload = {
        "model": "MM-SET-WASSA (Unified Single-File 5-Fold CV)",
        "device": str(device),
        "config": {k: v for k, v in cfg.items() if k != "KERNEL_WEIGHT_GRID"},
        "results": json_safe,
        "elapsed_seconds": round(perf_counter() - t_total, 2),
    }
    (out_dir / "summary_5fold_report.json").write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_summary(all_results, out_dir / "summary_5fold_tables.md")

    print(f"\n全部 {len(all_results)} 套数据集五折交叉验证完成！总耗时 {perf_counter() - t_total:.1f}s", flush=True)
    print(f"结果目录: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
