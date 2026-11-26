# 🎧 AudioLab – Blind Source Separation

### An Interactive Platform for Audio Source Separation and Performance Evaluation

AudioLab is an interactive Python application dedicated to **Blind Source Separation (BSS)**. It provides an experimental environment for generating audio mixtures, applying source separation algorithms, visualizing results, and evaluating the performance of different approaches.

The project explores classical signal processing techniques and deep learning-based approaches to understand and compare their capabilities in separating mixed audio signals.

---

## 🎯 Project Objectives

- Generate artificial mixtures from multiple audio sources.
- Implement classical Blind Source Separation algorithms.
- Explore deep learning approaches for audio source separation.
- Compare original, mixed, and estimated audio signals.
- Evaluate separation quality using objective performance metrics.
- Provide an interactive environment for experimentation and visualization.

## 🧠 Methods Under Study

### Classical Approaches

- **Independent Component Analysis (ICA)**
- **FastICA**
- **Independent Vector Analysis (IVA)**

### Deep Learning Approaches

Exploration of neural network-based source separation methods, with the objective of comparing data-driven approaches against classical BSS algorithms.

## ⚙️ Main Features

- Audio source loading.
- Audio mixture generation.
- Blind source separation.
- Waveform visualization.
- Spectrogram analysis.
- Audio playback.
- Quantitative performance evaluation.
- Comparison between original and estimated sources.

## 🏗️ Project Architecture

```text
AudioLab/
│
├── app.py
│
├── modules/
│   ├── classical_bss/
│   │   └── fastica.py
│   │
│   ├── deep_learning/
│   │
│   ├── evaluation/
│   │   └── bss_metrics.py
│   │
│   └── mixture/
│
├── utils/
│   └── audio_utils.py
│
├── data/
│   ├── sources/
│   └── mixtures/
│
├── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy, SciPy |
| Signal Processing | SciPy, SoundFile |
| Machine Learning | PyTorch |
| Visualization | Plotly |
| Web Application | Streamlit |
| Version Control | Git, GitHub |

## 📊 Performance Evaluation

The project uses objective metrics to assess the quality of source separation.

Evaluation includes:

- Signal-to-Distortion Ratio (SDR)
- Signal-to-Interference Ratio (SIR)
- Signal-to-Artifacts Ratio (SAR)

These metrics help compare the estimated sources with their original references.

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/samiraoulhi/AudioLab.git
cd AudioLab
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## 📸 Application Preview

Screenshots of the application and experimental results will be added here.

## 📌 Project Status

🚧 Currently under development.

The platform is being developed progressively, with a focus on classical BSS algorithms, deep learning approaches, and quantitative performance comparison.

## 👩‍💻 Author

**Samira OULHI**

Engineering background in Embedded Systems  
M2 Signal, Image and Machine Learning  
Université Toulouse III – Paul Sabatier

[GitHub](https://github.com/samiraoulhi)

---

*AudioLab – Exploring Blind Source Separation through Signal Processing and Artificial Intelligence.*
