
import streamlit as st
from pathlib import Path

import audioUI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = PROJECT_ROOT / "reference"

st.set_page_config(
    page_title="Pokémon Cry Lab",
    layout="wide"
)

st.title("Pokémon Cry Lab")

st.markdown("""
### Generation I Pokémon Cry Reconstruction

Reconstruct, generate, visualize and analyze
original Pokémon cries using Digital Signal Processing (DSP).

This project explores how classic Pokémon cries can be recreated
using Game Boy sound channel parameters and digital audio synthesis.
""")

st.divider()

st.header("About This Project")

st.markdown("""
Pokémon Cry Lab is an audio reconstruction and analysis project
focused on Generation I Pokémon cries.

Instead of simply playing an existing audio file, this application
attempts to recreate Pokémon cries using sound parameters based on
the original Game Boy audio system.

The generated audio is then compared with reference recordings
to investigate the differences between the reconstructed and
original sounds.
""")

with st.expander("Cry generator: How it works"):

    st.markdown("""
    ### Game Boy Audio Channels

    This project focuses on three channels:

    | Channel | Sound Type | Description |
    |---|---|---|
    | Channel 5 | Square Wave | Generates the first tonal component |
    | Channel 6 | Square Wave | Generates an additional tonal component |
    | Channel 8 | Noise | Adds noise-based sound components |

    Each channel is synthesized separately before being combined
    to reconstruct the Pokémon cry.

    ### Signal Mixing

    First, the two square wave channels are combined.

    Then, the noise channel is added.

    The square waves provide the tonal components,
    while the noise channel introduces additional irregular
    sound characteristics.

    ### Digital Signal Processing

    - **Waveform Generation:** Creates square wave and noise signals.
    - **Sampling:** Represents sound as discrete digital samples.
    - **Resampling:** Converts audio to a standard playback sample rate.
    - **Filtering:** Applies high-pass and low-pass filters.
    - **Signal Mixing:** Combines individual channels into one audio signal.
    """)


st.divider()


# pokemon list configuration

POKEMON_LIST = {
    "Bulbasaur": "bulbasaur.ogg",
    "Ivysaur": "ivysaur.ogg",
    "Venusaur": "venusaur.ogg",
    "Pikachu": "pikachu.ogg"
}

audioUI.render_audio_generator(POKEMON_LIST)

audioUI.render_audio_analysis(
    POKEMON_LIST,
    REFERENCE_DIR
)
