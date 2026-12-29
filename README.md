# MM-SET-WASSA: Multimodal Synchroextracting-Transform Bearing Fault Diagnosis & Knowledge-Grounded QA

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mm-set-wassa-diagnosis-mxmqufmjlym9tibjbdrvzz.streamlit.app/)

This repository hosts the complete deployable inference and web application for **MM-SET-WASSA** (*Multimodal Synchroextracting-Transform WASSA*), an explainable bearing fault diagnosis and knowledge-grounded question-answering system trained on **0.1 s** short vibration windows across four main benchmarks (**CWRU**, **HUB**, **SDUST**, and **Simulation**).

**Live Interactive Demo:** https://mm-set-wassa-diagnosis-mxmqufmjlym9tibjbdrvzz.streamlit.app/

## Key Capabilities

- **5-View Multimodal Physical Frontend (0.1 s Window)**: Extracts Hilbert envelope statistics, 192-band FFT spectra, logarithmic & linear Synchroextracting Transform (SET) energy ridges, 2D `64×48` SET time-frequency ridge maps, and multi-band high-order impulsiveness features (RMS, kurtosis, crest factor) from compact `0.1 s` vibration segments (`1,200` samples @ `12 kHz`).
- **Multimodal Neural Architecture & Causal Text Decoder**: Combines `MultiViewWASSA`, `SetMapEncoder`, `SignalAligner`, an autoregressive `SignalTextDecoder`, and a multi-block physical RBF kernel readout for calibrated posterior probabilities.
- **Offline Bearing Physics Knowledge Base & Literature Retrieval**: Integrates engineering rules (`K01`–`K09`), bearing kinematic frequency computation (`BPFO`, `BPFI`, `BSF`, `FTF` from geometry and RPM), and a local peer-reviewed SQLite literature database (`bearing_literature.sqlite3`) with zero external API dependencies.
- **Single-Viewport Publication-Ready Web Dashboard (`streamlit_app.py`)**: Upload any `.npy`, `.npz`, `.csv`, `.txt`, or `.mat` vibration signal (or run built-in real `0.1 s` examples) to inspect the predicted fault state, Top-3 calibrated probabilities, live 3-panel Time/FFT/SET plots, physical evidence, kinematics, literature citations, maintenance guidance, and multi-turn follow-up Q&A on a single screen.

## Pretrained Models & 5-Fold Leak-Free Performance (0.1 s Window)

All four `0.1 s` pretrained checkpoints are losslessly compressed (`float32` + `zlib`, `120.9 MB` total, `Δ = 0.0000%`) and bundled directly under `checkpoints/`:

| Dataset Model | Classes | Fault Categories | 5-Fold Accuracy (%) | 5-Fold Macro-F1 (%) | Checkpoint Size |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **CWRU** | 4 | Healthy, Inner Race, Outer Race, Rolling Element | 96.43 ± 2.81 | 96.29 ± 3.03 | 13.8 MB |
| **HUB** | 9 | Healthy + Moderate (`0.5×`) & Severe (`1.0×`) Inner/Outer/Ball/Compound | 94.86 ± 3.55 | 94.63 ± 3.80 | 31.0 MB |
| **SDUST** | 10 | Normal (`NC`) + `0.2` / `0.4` / `0.6 mm` Inner/Outer/Ball Crack Sizes | 93.72 ± 1.97 | 93.49 ± 2.31 | 62.3 MB |
| **Simulation** | 4 | Healthy, Inner Race, Outer Race, Rolling Element | 97.33 ± 2.40 | 97.31 ± 2.41 | 13.8 MB |

## Supported Vibration File Formats

- **`.npy` / `.npz`**: 1D `(N,)` or 2D `(C, N)` / `(N, C)` numeric arrays (auto-transposed when `C <= 12`).
- **`.csv` / `.txt`**: Comma-, tab-, semicolon-, or whitespace-delimited numeric tables (text headers are skipped automatically).
- **`.mat`**: Supports standard CWRU (`X*_BA_time`, `X*_DE_time`, `X*_FE_time`) keys as well as generic numeric vibration matrices.

## Deployment & Local Usage

### Option 1: Streamlit Community Cloud (1-Click Public Deployment)
1. Fork or push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/), click **Create app**, choose this repository, branch `main`, and main file **`streamlit_app.py`**.
3. Click **Deploy!** to obtain a public HTTPS endpoint.

### Option 2: Run Locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Repository Structure

```text
├── streamlit_app.py              # Single-viewport English web dashboard & multi-turn QA
├── mm_set_wassa_core.py          # MM-SET-WASSA model, 0.1 s SET frontend, causal decoder & KB retriever
├── inference_utils.py            # Universal vibration file parser & 3-panel live plot renderer
├── model_hub.py                  # Checkpoint resolver (local / HF Hub / GitHub Releases)
├── checkpoints/                  # 4 losslessly packed 0.1 s checkpoints (CWRU, HUB, SDUST, Simulation)
├── knowledge_base/               # English bearing knowledge JSON & offline SQLite literature DB
├── examples/                     # Built-in real 0.1 s vibration examples (.npy) for 1-click testing
└── requirements.txt              # Python dependencies
```
