import numpy as np
import streamlit as st

from utils.audio_utils import (
    read_audio,
    convert_to_mono,
    create_audio_bytes
)

from modules.visualization import (
    plot_waveform,
    plot_spectrogram
)


def show_mixture_generation():

    st.title("Mixture generation")

    st.write(
        "Import two audio sources and generate two mixtures "
        "using a configurable mixing matrix."
    )

    st.info(
        "You provide the two original audio files. "
        "AudioLab generates the mixtures."
    )

    # ==================================================
    # 1. IMPORT AUDIO
    # ==================================================

    st.subheader("1. Import source signals")

    c1, c2 = st.columns(2)

    with c1:
        file1 = st.file_uploader(
            "Source 1 - WAV",
            type=["wav"],
            key="source1_upload"
        )

    with c2:
        file2 = st.file_uploader(
            "Source 2 - WAV",
            type=["wav"],
            key="source2_upload"
        )

    if file1 is None or file2 is None:
        st.warning("Please import both audio files.")
        return

    try:
        audio1, sr1 = read_audio(file1)
        audio2, sr2 = read_audio(file2)

    except Exception as exc:
        st.error(f"Audio loading error: {exc}")
        return

    if sr1 != sr2:
        st.error(
            f"Different sampling rates: {sr1} Hz and {sr2} Hz. "
            "Use files with the same sampling rate."
        )
        return

    # ==================================================
    # 2. CONVERT TO MONO
    # ==================================================

    source1 = convert_to_mono(audio1)
    source2 = convert_to_mono(audio2)

    st.subheader("2. Source configuration")

    c1, c2 = st.columns(2)

    c1.metric("Source 1 duration", f"{len(source1)/sr1:.2f} s")
    c2.metric("Source 2 duration", f"{len(source2)/sr2:.2f} s")

    # ==================================================
    # 3. ALIGN SOURCES
    # ==================================================

    common_length = min(len(source1), len(source2))

    if common_length < 2:
        st.error("Audio files are too short.")
        return

    if len(source1) != len(source2):
        st.warning(
            "The sources have different durations. "
            "They will be cropped to the shortest duration."
        )

    source1 = source1[:common_length]
    source2 = source2[:common_length]

    # ==================================================
    # 4. SOURCE GAINS
    # ==================================================

    st.markdown("#### Source amplitudes")

    c1, c2 = st.columns(2)

    with c1:
        gain1 = st.slider(
            "Source 1 gain",
            0.0, 2.0, 1.0, 0.05
        )

    with c2:
        gain2 = st.slider(
            "Source 2 gain",
            0.0, 2.0, 1.0, 0.05
        )

    source1 = source1 * gain1
    source2 = source2 * gain2

    S = np.column_stack((source1, source2))

    # ==================================================
    # 5. MIXING MATRIX
    # ==================================================

    st.subheader("3. Configure mixing matrix")

    c1, c2 = st.columns(2)

    with c1:

        a11 = st.number_input(
            "a11", value=1.0, step=0.1, key="a11"
        )

        a12 = st.number_input(
            "a12", value=0.5, step=0.1, key="a12"
        )

    with c2:

        a21 = st.number_input(
            "a21", value=0.4, step=0.1, key="a21"
        )

        a22 = st.number_input(
            "a22", value=1.0, step=0.1, key="a22"
        )

    A = np.array([
        [a11, a12],
        [a21, a22]
    ])

    st.latex(
        r"A = \begin{bmatrix}"
        + f"{a11:.2f} & {a12:.2f} \\\\ "
        + f"{a21:.2f} & {a22:.2f}"
        + r"\end{bmatrix}"
    )

    determinant = np.linalg.det(A)

    st.metric("Determinant", f"{determinant:.4f}")

    if abs(determinant) < 1e-8:
        st.error(
            "The mixing matrix is singular. "
            "Modify its coefficients."
        )
        return

    # ==================================================
    # 6. GENERATE MIXTURES
    # ==================================================

    st.subheader("4. Generate mixtures")

    st.latex(r"X = SA^T")

    if st.button(
        "Generate mixtures",
        type="primary",
        use_container_width=True
    ):

        X = S @ A.T

        st.session_state.sources = S.copy()
        st.session_state.observations = X.copy()
        st.session_state.mixing_matrix = A.copy()
        st.session_state.sampling_rate = sr1

        st.session_state.source_names = [
            file1.name,
            file2.name
        ]

        st.success("Mixtures generated successfully!")

    # ==================================================
    # 7. DISPLAY GENERATED RESULTS
    # ==================================================

    X = st.session_state.observations

    if X is None:
        st.info("Click Generate mixtures to continue.")
        return

    S_saved = st.session_state.sources
    sr = st.session_state.sampling_rate

    st.subheader("5. Generated observations")

    c1, c2, c3 = st.columns(3)

    c1.metric("Observations", "2")
    c2.metric("Sampling rate", f"{sr:,} Hz")
    c3.metric("Duration", f"{len(X)/sr:.2f} s")

    # ==================================================
    # 8. WAVEFORM
    # ==================================================

    st.subheader("6. Waveform visualization")

    tabs = st.tabs([
        "Source 1",
        "Source 2",
        "Mixture 1",
        "Mixture 2"
    ])

    signals = [
        S_saved[:, 0],
        S_saved[:, 1],
        X[:, 0],
        X[:, 1]
    ]

    names = [
        "Original source 1",
        "Original source 2",
        "Mixture 1",
        "Mixture 2"
    ]

    for tab, signal, name in zip(tabs, signals, names):
        with tab:
            plot_waveform(signal, sr, name)

    # ==================================================
    # 9. AUDIO PLAYBACK
    # ==================================================

    st.subheader("7. Listen to mixtures")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Mixture 1**")
        st.audio(
            create_audio_bytes(X[:, 0], sr),
            format="audio/wav"
        )

    with c2:
        st.markdown("**Mixture 2**")
        st.audio(
            create_audio_bytes(X[:, 1], sr),
            format="audio/wav"
        )

    # ==================================================
    # 10. SPECTROGRAMS
    # ==================================================

    st.subheader("8. Mixture spectrograms")

    c1, c2 = st.columns(2)

    with c1:
        plot_spectrogram(
            X[:, 0], sr, "Mixture 1 spectrogram"
        )

    with c2:
        plot_spectrogram(
            X[:, 1], sr, "Mixture 2 spectrogram"
        )

    # ==================================================
    # 11. DOWNLOAD
    # ==================================================

    st.subheader("9. Export mixtures")

    c1, c2 = st.columns(2)

    with c1:
        st.download_button(
            "Download mixture 1",
            data=create_audio_bytes(X[:, 0], sr),
            file_name="mixture_1.wav",
            mime="audio/wav",
            use_container_width=True
        )

    with c2:
        st.download_button(
            "Download mixture 2",
            data=create_audio_bytes(X[:, 1], sr),
            file_name="mixture_2.wav",
            mime="audio/wav",
            use_container_width=True
        )

    stereo = np.column_stack((X[:, 0], X[:, 1]))

    st.download_button(
        "Download both mixtures (stereo WAV)",
        data=create_audio_bytes(stereo, sr),
        file_name="mixtures_stereo.wav",
        mime="audio/wav",
        use_container_width=True
    )

    # ==================================================
    # 12. SCIENTIFIC INFORMATION
    # ==================================================

    with st.expander("Scientific information"):

        st.write("Original sources are retained for evaluation.")

        st.write("Mixing matrix:")

        st.dataframe(
            st.session_state.mixing_matrix,
            use_container_width=True
        )

        st.write(
            "The original sources will not be provided "
            "to blind separation algorithms."
        )