# MM-SET-WASSA：多模态同步提取变换轴承故障智能诊断与知识库问答系统

本仓库为 **MM-SET-WASSA（Multimodal Synchroextracting-Transform WASSA）** 轴承故障诊断模型的完整可部署 Web 推理系统（支持 **Streamlit Community Cloud** 一键公网部署与本地运行）：

- **5 视图多模态物理前端**：Hilbert 包络统计 + 192 频带 FFT + SET 对数/线性频带 + 64×48 二维 SET 时频脊线图 + 多频带高阶冲击统计与物理幅值；
- **多模态神经架构 + 因果文本解码器**：`MultiViewWASSA` + `SetMapEncoder` + `SignalAligner` + `SignalTextDecoder`（自回归诊断词元解码）+ 多块物理 RBF 核读出融合；
- **离线轴承机理与学术文献知识库**：内置 `K01`–`K09` 工程规则、BPFO/BPFI/BSF/FTF 运动学理论频率计算与 98 条同行评审文献 SQLite 检索库（零外部 API 依赖）；
- **交互式诊断网页（`streamlit_app.py`）**：上传任意 `.npy` / `.npz` / `.csv` / `.txt` / `.mat` 振动数据文件，即可返回故障状态、Top-3 置信度、实测 SET 时频分析图、量化物理依据、文献出处及多轮追问对话。

## 内置 4 套预训练权重（无损轻量打包，总计 75.8 MB）

| 数据集模型 | 类别数 | 诊断类别 | 五折防泄漏准确率 (%) | Macro-F1 (%) | 权重体积 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **HIT** | 3 | 健康、内圈故障、外圈故障 | 100.00 ± 0.00 | 100.00 ± 0.00 | 16.0 MB |
| **CWRU** | 4 | 健康、内圈、外圈、滚动体 | 98.86 ± 1.76 | 98.93 ± 1.58 | 14.3 MB |
| **HUB** | 9 | 健康 + 中度/重度内圈/外圈/滚珠/复合 | 96.69 ± 4.41 | 96.37 ± 4.89 | 31.3 MB |
| **Simulation** | 4 | 健康、内圈、外圈、滚动体 | 97.25 ± 3.37 | 97.23 ± 3.40 | 14.1 MB |

## 一键部署到 Streamlit Community Cloud

1. 将本仓库推送至你的 GitHub（仓库已直接包含 4 套精简权重、知识库与 Linux 中文字体配置 `packages.txt`）。
2. 打开 [share.streamlit.io](https://share.streamlit.io/) → 点击 **Create app** → 选择本仓库、分支 `main`、主文件 **`streamlit_app.py`** → 点击 **Deploy!** 即可获得公网链接。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
