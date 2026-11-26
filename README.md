# AudioLab

Prototype Streamlit application for multichannel audio inspection and blind source separation.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

First milestone:
- Dashboard and navigation
- WAV upload
- Mono / multichannel audio playback
- Waveform and spectrogram inspection

The BSS, beamforming and deep-learning pages are currently placeholders. Algorithms will be implemented and validated in later milestones.
