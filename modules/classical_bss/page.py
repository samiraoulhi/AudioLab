import streamlit as st
import numpy as np
import plotly.graph_objects as go

from scipy.signal import spectrogram

from modules.classical_bss.fastica import run_fastica
from modules.evaluation.bss_metrics import (
    align_sources,
    compute_bss_metrics
)
from utils.audio_utils import create_audio_bytes


def plot_signal(signal, sr, title):
    """Affiche la forme d'onde d'un signal audio."""

    signal = np.asarray(signal)

    # Limiter le nombre de points affichés
    step = max(1, len(signal) // 10000)

    time = np.arange(0, len(signal), step) / sr

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time,
            y=signal[::step],
            mode="lines",
            name=title
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Temps (secondes)",
        yaxis_title="Amplitude",
        height=300
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_spectrum(signal, sr, title):
    """Affiche le spectrogramme d'un signal."""

    frequencies, times, Sxx = spectrogram(
        signal,
        fs=sr,
        nperseg=1024,
        noverlap=768
    )

    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    fig = go.Figure(
        data=go.Heatmap(
            x=times,
            y=frequencies,
            z=Sxx_db,
            colorscale="Viridis",
            colorbar=dict(title="dB")
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Temps (secondes)",
        yaxis_title="Fréquence (Hz)",
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)


def show_classical_bss():

    st.title("Classical Blind Source Separation")

    st.markdown("""
    Cette section permet de séparer les sources audio avec FastICA
    et d'évaluer la qualité de la séparation.
    """)

    if st.session_state.get("observations") is None:
        st.warning(
            "Génère d'abord les mélanges dans la section "
            "'Mixture generation'."
        )
        return

    X = st.session_state.observations
    sr = st.session_state.sampling_rate

    st.header("1. Input mixtures")

    col1, col2 = st.columns(2)

    with col1:
        plot_signal(X[:, 0], sr, "Mixture 1")

    with col2:
        plot_signal(X[:, 1], sr, "Mixture 2")

    st.header("2. FastICA configuration")

    max_iter = st.slider(
        "Maximum iterations",
        min_value=100,
        max_value=3000,
        value=1000,
        step=100
    )

    tolerance = st.select_slider(
        "Convergence tolerance",
        options=[1e-2, 1e-3, 1e-4, 1e-5],
        value=1e-4
    )

    if st.button(
        "Run FastICA",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner("Separating audio sources..."):

                estimated, model = run_fastica(
                    X,
                    max_iter=max_iter,
                    tol=tolerance
                )

                st.session_state.estimated_sources = estimated
                st.session_state.fastica_model = model

            st.success("FastICA separation completed!")

        except Exception as exc:
            st.error(f"FastICA error: {exc}")
            return

    estimated = st.session_state.get("estimated_sources")

    if estimated is None:
        st.info("Clique sur Run FastICA pour commencer.")
        return

    # Vérifier que les sources originales sont disponibles
    original = st.session_state.get("sources")

    if original is None:
        st.warning("Les sources originales sont nécessaires pour l'évaluation.")
        return

    # Aligner automatiquement les sources estimées
    estimated = align_sources(original, estimated)

    st.session_state.estimated_sources = estimated

    st.header("3. Estimated sources")

    tabs = st.tabs(["Estimated source 1", "Estimated source 2"])

    for i, tab in enumerate(tabs):

        with tab:

            st.subheader(f"Estimated source {i + 1}")

            plot_signal(
                estimated[:, i],
                sr,
                f"Estimated source {i + 1}"
            )

            plot_spectrum(
                estimated[:, i],
                sr,
                f"Spectrogram - Estimated source {i + 1}"
            )

            st.audio(
                create_audio_bytes(estimated[:, i], sr),
                format="audio/wav"
            )

    st.header("4. Original vs Estimated Sources")

    for i in range(2):

        st.subheader(f"Source {i + 1}")

        col1, col2 = st.columns(2)

        with col1:
            plot_signal(
                original[:, i],
                sr,
                f"Original source {i + 1}"
            )

            st.audio(
                create_audio_bytes(original[:, i], sr),
                format="audio/wav"
            )

        with col2:
            plot_signal(
                estimated[:, i],
                sr,
                f"Estimated source {i + 1}"
            )

            st.audio(
                create_audio_bytes(estimated[:, i], sr),
                format="audio/wav"
            )

        col1, col2 = st.columns(2)

        with col1:
            plot_spectrum(
                original[:, i],
                sr,
                f"Original spectrogram {i + 1}"
            )

        with col2:
            plot_spectrum(
                estimated[:, i],
                sr,
                f"Estimated spectrogram {i + 1}"
            )

    st.header("5. Performance evaluation")

    metrics = []

    for i in range(2):

        result = compute_bss_metrics(
         original,
         estimated[:, i],
        source_index=i
)

        metrics.append(result)

    metric_names = ["SI-SDR", "SDR", "SIR", "SAR"]

    for metric_name in metric_names:

        col1, col2 = st.columns(2)

        col1.metric(
            f"Source 1 - {metric_name}",
            f"{metrics[0][metric_name]:.2f} dB"
        )

        col2.metric(
            f"Source 2 - {metric_name}",
            f"{metrics[1][metric_name]:.2f} dB"
        )

    st.info("""
    **Interpretation :**

    - SI-SDR : mesure la qualité globale de la séparation.
    - SDR : mesure la distorsion globale.
    - SIR : mesure les interférences provenant des autres sources.
    - SAR : mesure les artefacts introduits par la séparation.

    En général, des valeurs plus élevées indiquent une meilleure séparation.
    """)

    st.caption(
        "Les sources originales servent uniquement de références "
        "pour l'évaluation. Elles ne sont jamais utilisées par FastICA."
    )