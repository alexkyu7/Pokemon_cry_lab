
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import io

from generator import generate_cry, OUTPUT_RATE
import TimeDomain
import FrequencyDomain

#audio generator UI

def render_audio_generator(pokemon_list):

    st.header("1. Pokémon Cry Generator")

    st.markdown("""
    Select a Pokémon and generate its cry using reconstructed
    Game Boy sound parameters.
    """)

    st.info(
        "Supported Pokémon: Bulbasaur, Ivysaur, Venusaur, and Pikachu."
    )

    pokemon = st.selectbox(
        "Select Pokémon",
        list(pokemon_list.keys())
    )

    if st.button("Generate Cry", type="primary"):

        with st.spinner("Generating Pokémon Cry..."):

            generated_channels = generate_cry(
                pokemon.lower(),
                return_channels=True
            )

            generated_audio = generated_channels["combined"]

            st.session_state.generated_audio = generated_audio
            st.session_state.generated_channels = generated_channels
            st.session_state.generated_sr = OUTPUT_RATE
            st.session_state.generated_pokemon = pokemon

        st.success(f"{pokemon} Cry generated successfully!")


# my generated audio UI

def render_generated_audio():

    generated_audio = st.session_state.generated_audio
    generated_sr = st.session_state.generated_sr

    st.divider()

    st.header("2. Generated Audio")

    st.markdown("""
    Listen to the reconstructed Pokémon cry below.
    """)

    audio_buffer = io.BytesIO()

    sf.write(
        audio_buffer,
        generated_audio,
        generated_sr,
        format="WAV",
        subtype="PCM_U8"
    )

    st.audio(
        audio_buffer.getvalue(),
        format="audio/wav"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Sample Rate",
            f"{generated_sr:,} Hz"
        )

    with col2:
        st.metric(
            "Duration",
            f"{len(generated_audio) / generated_sr:.3f} sec"
        )


# reference audio UI

def render_reference_audio(pokemon_list, reference_dir):

    selected_pokemon = st.session_state.generated_pokemon

    st.divider()

    st.header("3. Reference Audio")

    st.markdown("""
    Compare the generated cry with the original reference recording.
    """)

    reference_filename = pokemon_list[selected_pokemon]
    reference_path = reference_dir / reference_filename

    if not reference_path.exists():

        st.warning(
            f"Reference file not found: {reference_path}"
        )

        return None, None

    reference_audio, reference_sr = sf.read(
        reference_path,
        dtype="float64"
    )

    if reference_audio.ndim > 1:

        reference_audio = np.mean(
            reference_audio,
            axis=1
        )

    reference_buffer = io.BytesIO()

    sf.write(
        reference_buffer,
        reference_audio,
        reference_sr,
        format="WAV"
    )

    st.audio(
        reference_buffer.getvalue(),
        format="audio/wav"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Reference Sample Rate",
            f"{reference_sr:,} Hz"
        )

    with col2:
        st.metric(
            "Reference Duration",
            f"{len(reference_audio) / reference_sr:.3f} sec"
        )

    return reference_audio, reference_sr


# time domain analysis UI

def render_time_domain_analysis(
    reference_audio,
    reference_sr
):

    if reference_audio is None:
        return

    generated_audio = st.session_state.generated_audio
    generated_sr = st.session_state.generated_sr
    generated_channels = st.session_state.generated_channels

    st.divider()

    st.header("4. Time Domain Analysis")

    st.markdown("""
    Analyze the individual sound channels and observe how they
    contribute to the final reconstructed Pokémon cry.

    The time-domain graphs visualize the amplitude of each signal
    over time, allowing us to examine waveform characteristics
    and understand how multiple signals are combined.
    """)

    st.subheader("Individual Channel Waveforms")

    fig = TimeDomain.plot_time_domain(
        generated_audio,
        reference_audio,
        generated_sr,
        reference_sr,
        generated_channels=generated_channels
    )

    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Understanding the Waveforms"):

        st.markdown("""
        ### 1. Individual Sound Channels

        **Channel 5 - Square Wave**

        Generates the first tonal component of the Pokémon cry.

        **Channel 6 - Square Wave**

        Generates an additional tonal component with different
        frequency and amplitude characteristics.

        **Channel 8 - Noise**

        Generates an irregular waveform that introduces
        additional noise-based sound characteristics.

        ---

        ### 2. Square Waves Only

        This waveform represents the combination of Channel 5
        and Channel 6, without the noise channel.

        The two square wave signals are added sample by sample:

        This allows us to observe the combined tonal components
        before introducing noise.

        ---

        ### 3. Combined Cry

        The final waveform combines both square wave channels
        with the noise channel.

        This represents the reconstructed Pokémon cry.

        ---

        ### 4. Understanding Signal Mixing

        Comparing Square Waves Only with the Combined Cry
        helps demonstrate the contribution of the noise channel.

        - **Square Waves Only:** Shows the combined tonal components.
        - **Combined Cry:** Shows the tonal components with noise.

        The final waveform is also compared with the original
        reference recording to examine similarities and differences.

        ---

        The horizontal axis represents time in seconds,
        while the vertical axis represents signal amplitude.
        """)

def render_frequency_domain_analysis(
    reference_audio,
    reference_sr
):

    if reference_audio is None:
        return

    generated_audio = st.session_state.generated_audio
    generated_sr = st.session_state.generated_sr
    generated_channels = st.session_state.generated_channels

    st.divider()

    st.header("5. Frequency Domain Analysis")

    st.markdown("""
    Analyze the frequency characteristics of the reconstructed
    Pokémon cry using the Fast Fourier Transform (FFT).

    The frequency domain graphs illustrate the distribution
    of frequency components within each sound channel.
    """)

    fig = FrequencyDomain.plot_frequency_domain(
        generated_audio,
        reference_audio,
        generated_sr,
        reference_sr,
        generated_channels=generated_channels
    )

    st.pyplot(fig)

    plt.close(fig)

    with st.expander("Understanding the Frequency Domain"):

        st.markdown("""
        ### 1. Individual Sound Channels

        **Channel 5 - Square Wave**

        Displays the frequency components of the first tonal
        component.

        **Channel 6 - Square Wave**

        Displays the frequency components of the additional
        tonal component.

        **Channel 8 - Noise**

        Displays the frequency components of the noise channel,
        which typically has a broad frequency spectrum.

        ---

        ### 2. Square Waves Only

        This graph shows the combined frequency components of
        Channel 5 and Channel 6, without the noise channel.

        Square waves produce harmonic frequencies corresponding
        to their fundamental frequencies. The magnitude of these
        harmonics generally decreases as frequency increases,
        creating the downward-sloping appearance of the spectrum.

        This is a characteristic of square waves, where higher-order
        harmonics typically have lower amplitudes than the fundamental
        frequency.

        The spectrum also contains multiple overlapping frequency
        components because both channels generate different pitches
        and change frequencies throughout the Pokémon cry.

        This results in a complex frequency distribution rather
        than a series of perfectly isolated peaks.

        ---

        ### 4. Generated vs Reference

        This graph compares the frequency spectrum of the
        reconstructed Pokémon cry with the original reference audio.

        The reference audio has a sampling rate of 10,512 Hz,
        resulting in a Nyquist frequency of 5,256 Hz.

        Therefore, the frequency comparison is restricted to
        5,256 Hz to ensure that both generated and reference
        signals are displayed over the same frequency range.

        This comparison helps identify similarities and differences
        in their frequency distributions and harmonic structures.   
        
        ---

        ### 4. Understanding Frequency Characteristics

        Comparing Square Waves Only with the Combined Cry
        helps demonstrate how noise affects the overall
        frequency spectrum.

        The final graph also compares the generated cry with
        the original reference recording to examine similarities
        and differences in frequency content.

        The horizontal axis represents frequency in Hertz (Hz),
        while the vertical axis represents magnitude in decibels (dB).
        """)

def render_audio_analysis(pokemon_list, reference_dir):

    if "generated_audio" not in st.session_state:
        st.info(
            "Select a Pokémon and click Generate Cry to begin "
            "audio generation and analysis."
        )
        return

    render_generated_audio()

    reference_audio, reference_sr = render_reference_audio(
        pokemon_list,
        reference_dir
    )

    render_time_domain_analysis(
        reference_audio,
        reference_sr
    )

    render_frequency_domain_analysis(
        reference_audio,
        reference_sr
    )
