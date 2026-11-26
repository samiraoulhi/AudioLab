import numpy as np
import streamlit as st
import plotly.graph_objects as go

from scipy.signal import spectrogram


def plot_waveform(audio, sr, title, max_points=20000):

    audio = np.asarray(audio).flatten()

    if len(audio) == 0:
        st.warning("No audio samples available.")
        return

    stride = max(1, int(np.ceil(len(audio) / max_points)))

    times = np.arange(0, len(audio), stride) / sr

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=times,
            y=audio[::stride],
            mode="lines",
            name=title,
            line=dict(width=1)
        )
    )

    fig.update_layout(
        title=title,
        height=300,
        template="plotly_white",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_spectrogram(audio, sr, title):

    audio = np.asarray(audio).flatten()

    if len(audio) < 2:
        st.warning("Audio is too short.")
        return

    nperseg = min(1024, len(audio))
    noverlap = min(768, nperseg - 1)

    f, t, sxx = spectrogram(
        audio,
        fs=sr,
        nperseg=nperseg,
        noverlap=noverlap
    )

    power_db = 10 * np.log10(sxx + 1e-12)

    fig = go.Figure(
        data=go.Heatmap(
            x=t,
            y=f,
            z=power_db,
            colorscale="Viridis",
            colorbar=dict(title="dB")
        )
    )

    fig.update_layout(
        title=title,
        height=380,
        template="plotly_white",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)