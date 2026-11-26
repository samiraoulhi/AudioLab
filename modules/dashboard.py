import streamlit as st


def show_dashboard():

    st.markdown("""
    <div class="hero">
        <h1>AudioLab</h1>
        <p>
            Analyse, séparation et comparaison des sources audio
            avec le traitement du signal et l'intelligence artificielle.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Methods", "6", "Planned")

    audio_count = 0

    if st.session_state.sources is not None:
        audio_count += 2

    if st.session_state.observations is not None:
        audio_count += 2

    c2.metric("Audio signals", str(audio_count))

    c3.metric(
        "Mixture generated",
        "Yes" if st.session_state.observations is not None else "No"
    )

    st.subheader("Project workflow")

    steps = [
        ("01", "Audio acquisition",
         "Import and inspect audio files."),
        ("02", "Mixture generation",
         "Generate mixtures from two sources."),
        ("03", "Beamforming",
         "Spatial filtering: DSB, MVDR and LCMV."),
        ("04", "Classical BSS",
         "FastICA, AuxIVA and ILRMA."),
        ("05", "Deep Learning",
         "Neural source separation models."),
    ]

    cols = st.columns(5)

    for col, (number, title, description) in zip(cols, steps):

        with col:
            st.markdown(f"### {number}")
            st.markdown(f"**{title}**")
            st.caption(description)

    st.info(
        "Start with Audio acquisition, then generate your mixtures."
    )