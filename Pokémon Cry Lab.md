
# Pokémon Cry Lab
### Reconstruction and DSP Analysis of Generation I Pokémon Cries

Pokémon Cry Lab is a Python-based audio synthesis and digital signal processing (DSP) project that explores the reconstruction of Generation I Pokémon cries using original Game Boy sound definitions.

The project analyzes the original sound data, recreates audio using waveform synthesis, and applies DSP techniques to visualize and compare reconstructed cries against reference recordings.

---

## Project Overview

Generation I Pokémon cries were produced using the Game Boy's limited sound hardware. Despite these hardware limitations, Pokémon cries feature distinctive variations in pitch, duration, waveform, and tonal characteristics.

This project investigates how these sounds can be reconstructed using a limited collection of original sound definitions and adjustable audio synthesis parameters.

The application provides an interactive environment for generating Pokémon cries, exploring their sound characteristics, and understanding the DSP techniques behind their reconstruction.

## Project Objectives

1. **Original Sound Data Analysis**
   - Examine Assembly-based Game Boy sound definitions from the original Pokémon Red and Blue source code.
   - Identify reusable base cry patterns and their corresponding Pokémon.

2. **Audio Synthesis**
   - Reconstruct Game Boy square wave and noise channel behavior using Python.
   - Translate original sound parameters into audio synthesis instructions.

3. **Digital Signal Processing**
   - Generate and visualize audio waveforms in the time domain.
   - Apply FFT to analyze frequency components in the frequency domain.
   - Examine how pitch, amplitude, and duration affect the resulting sound.

4. **Pokémon Cry Reconstruction**
   - Reconstruct selected Generation I Pokémon cries using original sound definitions.
   - Apply Pokémon-specific parameters to modify pitch, duration, and tonal characteristics.

5. **Audio Comparison**
   - Compare reconstructed cries with reference recordings.
   - Examine differences between synthesized and original audio through waveform and frequency analysis.

---

## Data Sources

This project uses the following resources for original sound definitions, cry identification, and reference recordings.

- [pret/pokered](https://github.com/pret/pokered/tree/master/audio/sfx): Original Pokémon Red sound effect definitions written in Game Boy Assembly
- [Helix Chamber](https://helixchamber.com/media/gen1_base_cry_list/): Generation I base cry identification and Pokémon mapping
- [PokeAPI Cries](https://github.com/PokeAPI/cries): Reference Pokémon cry recordings in OGG format

## Technologies & Libraries

- **Python** – Main programming language
- **NumPy** – Numerical operations and signal processing
- **SciPy** – Signal processing and FFT analysis
- **Matplotlib** – Waveform and frequency spectrum visualization
- **SoundFile** – Audio file processing and WAV generation
- **Streamlit** – Interactive application interface

### Development Assistance
- ChatGPT
- Claude

---

## DSP Concepts

The project explores several fundamental digital audio concepts:

- **Waveform Synthesis:** Generating audio signals using square waves and noise.
- **Time-Domain Analysis:** Examining amplitude changes over time.
- **Frequency-Domain Analysis:** Using FFT to identify frequency components.
- **Pitch Manipulation:** Adjusting oscillator frequencies to reproduce different cry characteristics.
- **Signal Duration:** Controlling note lengths and timing.
- **Audio Comparison:** Evaluating reconstructed signals against reference recordings.

---

## Expected Outcomes

The final deliverable is an interactive Python prototype capable of:

- Reconstructing selected Generation I Pokémon cries from original Game Boy sound definitions.
- Generating audio using square wave and noise synthesis.
- Visualizing generated audio through time-domain waveforms.
- Analyzing frequency characteristics using FFT.
- Comparing synthesized cries with reference recordings.
- Supporting future expansion to all 38 identified Generation I base cries.

The project aims to demonstrate how original game audio can be studied and reconstructed using fundamental DSP concepts and modern Python tools.

---

## Project Scope

**Development Timeline:** 3 Weeks

**Initial Implementation:** Selected Generation I Pokémon cries

**Future Expansion:** All 38 identified base cry patterns

