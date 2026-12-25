# MM-SET-WASSA: Multimodal Synchroextracting-Transform Bearing Fault Diagnosis & Knowledge-Grounded QA

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mm-set-wassa-diagnosis-mxmqufmjlym9tibjbdrvzz.streamlit.app/)

This repository hosts the complete deployable inference and web application for **MM-SET-WASSA** (*Multimodal Synchroextracting-Transform WASSA*), an explainable bearing fault diagnosis and knowledge-grounded question-answering system.

**Live Interactive Demo:** https://mm-set-wassa-diagnosis-mxmqufmjlym9tibjbdrvzz.streamlit.app/

## Key Capabilities

- **5-View Multimodal Physical Frontend**: Extracts Hilbert envelope statistics, 192-band FFT spectra, logarithmic & linear Synchroextracting Transform (SET) energy ridges, 2D `64×48` SET time-frequency ridge maps, and multi-band high-order impulsiveness features (RMS, kurtosis, crest factor).
- **Multimodal Neural Architecture & Causal Text Decoder**: Combines `MultiViewWASSA`, `SetMapEncoder`, `SignalAligner`, an autoregressive `SignalTextDecoder`, and a multi-block physical RBF kernel readout for calibrated posterior probabilities.
- **Offline Bearing Physics Knowledge Base & Literature Retrieval**: Integrates engineering rules (`K01`–`K09`), bearing kinematic frequency computation (`BPFO`, `BPFI`, `BSF`, `FTF` from geometry and RPM), and a local peer-reviewed SQLite literature database (`bearing_literature.sqlite3`) with zero external API dependencies.
- **Single-Viewport Publication-Ready Web Dashboard (`streamlit_app.py`)**: Upload any `.npy`, `.npz`, `.csv`, `.txt`, or `.mat` vibration signal (or run built-in real examples) to view the predicted fault state, Top-3 calibrated probabilities, live 3-panel Time/FFT/SET plots, physical evidence, kinematics, literature citations, maintenance guidance, and interactive follow-up Q&A on a single screen.

## Pretrained Models & 5-Fold Leak-Free Performance

All four pretrained checkpoints are losslessly compressed (`float32` + `zlib`, `75.8 MB` total) and bundled directly under `checkpoints/`:

| Dataset Model | Classes | Fault Categories | 5-Fold Accuracy (%) | 5-Fold Macro-F1 (%) | Checkpoint Size |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **HIT** | 3 | Healthy, Inner Race, Outer Race | 100.00 ± 0.00 | 100.00 ± 0.00 | 16.0 MB |
| **CWRU** | 4 | Healthy, Inner Race, Outer Race, Rolling Element | 98.86 ± 1.76 | 98.93 ± 1.58 | 14.3 MB |
| **HUB** | 9 | Healthy + Moderate (`0.5×`) & Severe (`1.0×`) Inner/Outer/Ball/Compound | 96.69 ± 4.41 | 96.37 ± 4.89 | 31.3 MB |
| **Simulation** | 4 | Healthy, Inner Race, Outer Race, Rolling Element | 97.25 ± 3.37 | 97.23 ± 3.40 | 14.1 MB |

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
├── streamlit_app.py              # Single-viewport English web dashboard & interactive QA
├── mm_set_wassa_core.py          # MM-SET-WASSA model, SET frontend, causal decoder & KB retriever
├── inference_utils.py            # Universal vibration file parser & 3-panel live plot renderer
├── model_hub.py                  # Checkpoint resolver (local / HF Hub / GitHub Releases)
├── checkpoints/                  # 4 losslessly packed pretrained checkpoints (HIT, CWRU, HUB, Simulation)
├── knowledge_base/               # English bearing knowledge JSON & offline SQLite literature DB
├── examples/                     # Built-in real vibration examples (.npy) for 1-click testing
└── requirements.txt              # Python dependencies
```
