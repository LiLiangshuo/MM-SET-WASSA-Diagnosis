# -*- coding: utf-8 -*-
"""
MM-SET-WASSA 多模态轴承故障智能诊断与知识库问答 Web 应用（Streamlit Community Cloud 版）
直接上传 .npy / .npz / .csv / .txt / .mat 振动数据文件，返回：
  1. 故障状态判断与 Top-3 综合融合置信度
  2. 实测波形、单边 FFT 谱与 SET 同步提取时频脊线图
  3. 因果文本解码原生输出 + 量化物理证据 + 轴承运动学理论频 + 98 条同行评审文献检索支撑
  4. 多轮追问交互（物理依据 / 故障机理与文献 / 运维建议与边界 / 双文件对比）
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

import mm_set_wassa_core as mm
from inference_utils import load_vibration_file, render_live_signal_analysis_figure
from model_hub import get_checkpoint_path


BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
EXAMPLE_DIR = BASE_DIR / "examples"

DATASET_META = {
    "HIT": {
        "label": "HIT — 航空发动机轴承 (3 类：健康/内圈/外圈)",
        "example": EXAMPLE_DIR / "HIT_inner_fault.npy",
        "example_name": "HIT 内圈故障示例 (HIT_inner_fault.npy)",
        "default_fs": 12000,
        "default_rpm": 3000.0,
    },
    "CWRU": {
        "label": "CWRU — SKF 6205 轴承 (4 类：健康/内圈/外圈/滚动体)",
        "example": EXAMPLE_DIR / "CWRU_inner_fault.npy",
        "example_name": "CWRU 内圈故障示例 (CWRU_inner_fault.npy)",
        "default_fs": 12000,
        "default_rpm": 1750.0,
    },
    "HUB": {
        "label": "HUB — 多严重度三向轴承 (9 类：健康 + 中/重度故障)",
        "example": EXAMPLE_DIR / "HUB_severe_inner_fault.npy",
        "example_name": "HUB 重度内圈故障示例 (HUB_severe_inner_fault.npy)",
        "default_fs": 12000,
        "default_rpm": 1500.0,
    },
    "Simulation": {
        "label": "Simulation — 校准仿真轴承 (4 类：健康/内圈/外圈/滚动体)",
        "example": EXAMPLE_DIR / "Simulation_outer_fault.npy",
        "example_name": "Simulation 外圈故障示例 (Simulation_outer_fault.npy)",
        "default_fs": 12000,
        "default_rpm": 1800.0,
    },
}


@st.cache_resource(max_entries=2, show_spinner="正在加载 MM-SET-WASSA 预训练权重与轴承知识库...")
def load_engine(dataset_name: str) -> mm.MMSetWASSADiagnosticEngine:
    ckpt_path = get_checkpoint_path(dataset_name)
    cfg = dict(mm.CONFIG)
    cfg["KB_DIR"] = str(KB_DIR)
    return mm.MMSetWASSADiagnosticEngine(ckpt_path, dataset_name, kb_dir=KB_DIR, cfg=cfg, device="auto")


def format_report_markdown(record: dict[str, Any], load_note: str) -> str:
    ev = record["evidence"]
    kb = record["knowledge"]
    gen = record["decoder_generated"]
    sev = f"（{kb['severity']}）" if kb.get("severity") else ""

    lines = [
        f"#### 因果解码器原生输出与观测证据",
        f"- **因果 Transformer 解码序列**：`{gen['raw_text']}`",
        f"- **观测词元 `<obs>`**：`{ev['obs_cue']}` | **文件解析**：{load_note}",
        "",
        "#### 一、量化物理信号证据",
        f"- **有效通道 / 采样率**：{ev['n_active_channels']} 路（原始 `{ev['orig_fs']:,} Hz` → 分析 `{ev['eff_fs']:,} Hz`）",
        f"- **Hilbert 包络均值区间**：`{ev['env_min']} – {ev['env_max']}`",
        f"- **FFT 最强谱峰**：`{ev['fft_peak_hz']} Hz`",
        f"- **SET 同步提取主峰**：对数频带 `{ev['set_log_peak_hz']} Hz`；等宽主共振带 `{ev['set_lin_band_hz'][0]} – {ev['set_lin_band_hz'][1]} Hz`",
        f"- **通道高阶冲击统计**：RMS = `{ev['ch_rms']}`；峭度 = `{ev['ch_kurtosis']}`；峰值因子 = `{ev['ch_crest_factor']}`",
    ]

    if kb.get("kinematics"):
        kin = kb["kinematics"]
        ord_s = "，".join(f"`{k}={v}×`" for k, v in kin["orders"].items())
        lines.append("")
        lines.append("#### 二、轴承理论运动学特征频率")
        if kin["freqs_hz"]:
            hz_s = "，".join(f"`{k}={v} Hz`" for k, v in kin["freqs_hz"].items() if k != "f_r")
            lines.append(f"- 转速 **{kin['rpm']} RPM**（转频 `f_r = {kin['freqs_hz']['f_r']} Hz`）：理论阶次 {ord_s}")
            lines.append(f"- 理论故障特征频率：{hz_s}")
        else:
            lines.append(f"- 无实测转速，理论无量纲阶次：{ord_s}")

    if kb.get("mechanism"):
        lines.append("")
        lines.append(f"#### 三、轴承知识库机理分析（{kb['family_cn']}{sev}）")
        lines.append(kb["mechanism"])
        for r in kb.get("rules", [])[:3]:
            lines.append(f"- **[{r['id']}] {r['title']}**（`{r['kinematic_formula']}`）：{r['description']}")

    if kb.get("literature"):
        lines.append("")
        lines.append("#### 四、检索到的同行评审学术文献支撑（`bearing_literature.sqlite3`）")
        for idx, lit in enumerate(kb["literature"], 1):
            lines.append(
                f"{idx}. **[{lit['id']}]** {lit['statement']}  \n"
                f"   *出处：{lit['source_title']} ({lit['year']}, {lit['locator']})*"
            )

    if kb.get("verification") or kb.get("maintenance"):
        lines.append("")
        lines.append("#### 五、现场核验与运维建议")
        if kb.get("verification"):
            lines.append(f"- **复核要点**：{kb['verification']}")
        if kb.get("maintenance"):
            lines.append(f"- **运维建议**：{kb['maintenance']}")

    return "\n".join(lines)


def execute_diagnosis(file_path: Path, display_name: str, dataset_name: str,
                      fs: int, rpm: float | None, question: str) -> dict[str, Any]:
    wave_arr, valid_ch, load_note = load_vibration_file(file_path, dataset_hint=dataset_name)
    engine = load_engine(dataset_name)
    record = engine.diagnose_waveform(
        wave_arr,
        fs=fs,
        valid_channels=valid_ch,
        sample_name=f"{dataset_name}/{display_name}",
        question=question or mm.STATUS_QUESTION,
        rpm=rpm,
        top_k_lit=3,
    )
    return {
        "record": record,
        "load_note": load_note,
        "wave_arr": wave_arr,
        "valid_ch": valid_ch,
        "fs": fs,
        "display_name": display_name,
        "dataset": dataset_name,
    }


def main():
    st.set_page_config(
        page_title="MM-SET-WASSA 轴承故障智能诊断与知识库问答",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("⚙️ MM-SET-WASSA 多模态轴承故障智能诊断与知识库问答系统")
    st.caption(
        "上传振动信号文件（.npy / .npz / .csv / .txt / .mat）或使用内置真实示例，系统自动完成 "
        "SET 同步提取时频分析 → 多模态 WASSA 神经编码 + 因果文本解码 + 多块物理核读出 → 本地轴承知识库与 98 条文献检索。"
    )

    if "diag_result" not in st.session_state:
        st.session_state.diag_result = None
    if "prev_record" not in st.session_state:
        st.session_state.prev_record = None
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    with st.sidebar:
        st.header("1. 模型与输入配置")
        ds_keys = list(DATASET_META.keys())
        dataset_name = st.selectbox(
            "选择 MM-SET-WASSA 预训练模型",
            options=ds_keys,
            index=1,
            format_func=lambda k: DATASET_META[k]["label"],
        )
        meta = DATASET_META[dataset_name]

        input_mode = st.radio(
            "选择输入方式",
            options=["上传本地振动文件", "使用内置示例文件（一键试用）"],
            index=0,
        )

        uploaded_file = None
        if input_mode == "上传本地振动文件":
            uploaded_file = st.file_uploader(
                "上传振动数据文件",
                type=["npy", "npz", "csv", "txt", "mat"],
                help="支持 1D/多通道 .npy/.npz、带/不带表头的 .csv/.txt，以及 CWRU/通用 .mat 文件。",
            )
        else:
            st.info(f"当前示例：**{meta['example_name']}**")

        col_fs, col_rpm = st.columns(2)
        with col_fs:
            fs_val = int(st.number_input("采样率 (Hz)", min_value=256, max_value=200000, value=meta["default_fs"], step=100))
        with col_rpm:
            use_rpm = st.checkbox("输入转速算理论频", value=True)
            rpm_val = float(st.number_input("转速 (RPM)", min_value=1.0, max_value=30000.0, value=meta["default_rpm"], step=50.0)) if use_rpm else None

        question_in = st.text_input("诊断提问", value=mm.STATUS_QUESTION)
        run_clicked = st.button("🔍 开始诊断与知识库检索", type="primary", width="stretch")

        st.divider()
        st.markdown(
            "**4 套主实验五折精度**\n"
            "- HIT (3类)：`100.00%`\n"
            "- CWRU (4类)：`98.86%`\n"
            "- HUB (9类)：`96.69%`\n"
            "- Simulation (4类)：`97.25%`"
        )

    if run_clicked:
        if input_mode == "上传本地振动文件":
            if uploaded_file is None:
                st.warning("请先在左侧上传一个振动数据文件（或切换为「使用内置示例文件」一键体验）。")
            else:
                with st.spinner("正在执行 SET 同步提取时频分析、多模态神经网络推理与知识库检索..."):
                    suffix = Path(uploaded_file.name).suffix or ".npy"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                        tf.write(uploaded_file.getbuffer())
                        tmp_path = Path(tf.name)
                    try:
                        res = execute_diagnosis(tmp_path, uploaded_file.name, dataset_name, fs_val, rpm_val, question_in)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    if st.session_state.diag_result is not None:
                        st.session_state.prev_record = st.session_state.diag_result["record"]
                    st.session_state.diag_result = res
                    rec = res["record"]
                    st.session_state.chat_messages = [
                        {"role": "assistant", "content": (
                            f"已完成文件 `{uploaded_file.name}` 的多模态 SET 诊断：判断状态为 **{rec['pred_cn']}**（融合置信度 **{rec['confidence_pct']:.2f}%**）。"
                            "你可以点击下方快捷按钮或直接输入问题追问依据、机理文献或运维建议。"
                        )}
                    ]
        else:
            ex_path = meta["example"]
            with st.spinner(f"正在诊断内置示例 {ex_path.name} ..."):
                res = execute_diagnosis(ex_path, ex_path.name, dataset_name, fs_val, rpm_val, question_in)
                if st.session_state.diag_result is not None:
                    st.session_state.prev_record = st.session_state.diag_result["record"]
                st.session_state.diag_result = res
                rec = res["record"]
                st.session_state.chat_messages = [
                    {"role": "assistant", "content": (
                        f"已完成示例文件 `{ex_path.name}` 的多模态 SET 诊断：判断状态为 **{rec['pred_cn']}**（融合置信度 **{rec['confidence_pct']:.2f}%**）。"
                        "可继续在下方追问物理依据、文献出处或与上一份文件对比。"
                    )}
                ]

    res = st.session_state.diag_result
    if res is None:
        st.info("👈 请在左侧上传一个振动文件（或选择「使用内置示例文件」），然后点击 **「🔍 开始诊断与知识库检索」**。")
        return

    rec = res["record"]
    ev = rec["evidence"]

    # 1. 顶部核心指标卡片
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("诊断状态", f"{rec['pred_cn']}", f"原始标签: {rec['pred_label']}")
    c2.metric("综合融合置信度", f"{rec['confidence_pct']:.2f}%")
    c3.metric("SET 对数主峰", f"{ev['set_log_peak_hz']} Hz", f"FFT 主峰 {ev['fft_peak_hz']} Hz")
    c4.metric("通道与采样率", f"{ev['n_active_channels']} ch", f"{ev['eff_fs']:,} Hz")

    # 2. Top-3 置信度条
    st.subheader("Top-3 类别融合概率分布")
    prob_cols = st.columns(len(rec["top_probs"]))
    for col, item in zip(prob_cols, rec["top_probs"]):
        with col:
            st.write(f"**{item['cn_name']}** (`{item['label']}`) — **{item['prob_pct']:.2f}%**")
            st.progress(min(1.0, max(0.0, item["prob_pct"] / 100.0)))

    # 3. 实测三联物理图（时域 + FFT + SET 时频脊线图）
    st.subheader("实测信号时域波形 / FFT 频谱 / SET 同步提取时频脊线图")
    fig = render_live_signal_analysis_figure(
        res["wave_arr"], res["valid_ch"], res["fs"], mm,
        title_prefix=f"{res['display_name']} | 诊断结果：{rec['pred_cn']} ({rec['confidence_pct']:.2f}%)",
    )
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # 4. 完整诊断报告与知识库文献依据
    st.subheader("完整诊断依据、机理分析与学术文献支撑")
    st.markdown(format_report_markdown(rec, res["load_note"]))

    # 5. 多轮追问区
    st.divider()
    st.subheader("💬 多轮诊断追问（实时调用本地轴承知识库与文献库）")

    q_cols = st.columns(4)
    quick_q = None
    if q_cols[0].button("📌 追问物理依据", width="stretch"):
        quick_q = "为什么给出这个判断？有哪些具体谱峰和物理依据？"
    if q_cols[1].button("📚 追问机理与文献", width="stretch"):
        quick_q = "这个故障的物理机理是什么？知识库里有哪些文献支撑？"
    if q_cols[2].button("🛠️ 追问运维建议与边界", width="stretch"):
        quick_q = "下一步应该怎么复查和维修？有哪些局限或边界？"
    if q_cols[3].button("⚖️ 与上一文件对比", width="stretch"):
        quick_q = "和上一条诊断记录对比一下"

    for m in st.session_state.chat_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_q = st.chat_input("输入追问，例如：为什么这样判断？BPFI 是什么？需要停机维修吗？")
    active_q = quick_q or user_q
    if active_q:
        engine = load_engine(res["dataset"])
        ans = engine.answer_followup(rec, active_q, prev_record=st.session_state.prev_record)
        st.session_state.chat_messages.append({"role": "user", "content": active_q})
        st.session_state.chat_messages.append({"role": "assistant", "content": ans})
        st.rerun()


if __name__ == "__main__":
    main()
