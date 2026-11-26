import streamlit as st

from modules.dashboard import show_dashboard
from modules.acquisition import show_acquisition
from modules.mixture import show_mixture_generation
from modules.classical_bss.page import show_classical_bss

# Configuration
st.set_page_config(
    page_title="AudioLab | Source Separation",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Style
st.markdown("""
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background: #f4f7fb;
        border: 1px solid #e3eaf3;
        padding: 14px 16px;
        border-radius: 12px;
    }

    .hero {
        padding: 26px 30px;
        border-radius: 16px;
        color: white;
        background: linear-gradient(115deg, #14406f, #1f5fa6);
        margin-bottom: 22px;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
    }

    .hero p {
        margin: 8px 0 0 0;
        opacity: .9;
    }
</style>
""", unsafe_allow_html=True)


# Initialisation des données de session
defaults = {
    "sources": None,
    "observations": None,
    "mixing_matrix": None,
    "sampling_rate": None,
    "source_names": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Navigation
st.sidebar.title("🎧 AudioLab")
st.sidebar.caption("Blind Source Separation & Audio Analysis")

section = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Audio acquisition",
        "Mixture generation",
        "Classical BSS",
        "Deep Learning",
        "Beamforming",
        "Comparison",
        "Results",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Version 0.2 · Modular architecture")


# Pages
if section == "Dashboard":
    show_dashboard()

elif section == "Audio acquisition":
    show_acquisition()

elif section == "Mixture generation":
    show_mixture_generation()

elif section == "Classical BSS":
    show_classical_bss()

elif section == "Deep Learning":
    st.title("Deep Learning Separation")
    st.info("Deep learning models will be integrated here.")
    st.markdown("""
    - Conv-TasNet
    - DPRNN
    - TF-GridNet
    """)

elif section == "Beamforming":
    st.title("Beamforming")
    st.info("Beamforming methods will be integrated here.")
    st.markdown("""
    - DSB
    - MVDR
    - LCMV
    """)

elif section == "Comparison":
    st.title("Method Comparison")
    st.info("The comparison module will be developed later.")

elif section == "Results":
    st.title("Results")
    st.info("The results module will be developed later.")