import streamlit as st
from modules.mixture import show_mixture_generation
from utils.audio_utils import read_audio
from modules.visualization import (
    plot_waveform,
    plot_spectrogram
)

def show_acquisition():

    st.title("Audio acquisition")

    st.write(
        "Import a WAV file to inspect its duration, sampling rate, "
        "channels, waveform and spectrogram."
    )

    uploaded = st.file_uploader(
        "Choose a WAV audio file",
        type=["wav"],
        key="acquisition_upload"
    )

    if uploaded is None:

        st.info("Upload a WAV file to begin.")
        return

    try:
        audio, sr = read_audio(uploaded)

    except Exception as exc:
        st.error(f"Unable to read audio: {exc}")
        return

    n_samples, n_channels = audio.shape

    duration = n_samples / sr

    st.audio(uploaded.getvalue(), format="audio/wav")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Sampling rate", f"{sr:,} Hz")
    c2.metric("Duration", f"{duration:.2f} s")
    c3.metric("Channels", str(n_channels))
    c4.metric("Samples", f"{n_samples:,}")

    st.subheader("Waveform")

    selected_channel = st.selectbox(
        "Channel to display",
        options=list(range(n_channels)),
        format_func=lambda x: f"Channel {x + 1}"
    )

    signal = audio[:, selected_channel]

    plot_waveform(
        signal,
        sr,
        f"Channel {selected_channel + 1}"
    )

    st.subheader("Spectrogram")

    plot_spectrogram(
        signal,
        sr,
        f"Spectrogram - Channel {selected_channel + 1}"
    )

    st.caption(
        "The original audio is kept unchanged."
    )