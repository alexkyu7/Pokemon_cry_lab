import numpy as np
import matplotlib.pyplot as plt


def calculate_fft(audio, sample_rate):

    audio = np.asarray(audio).flatten()

    if len(audio) == 0:
        return np.array([]), np.array([])

    # Remove DC offset
    audio = audio - np.mean(audio)

    # Apply Hann window
    window = np.hanning(len(audio))

    # FFT
    fft_result = np.fft.rfft(audio * window)

    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1.0 / sample_rate
    )

    # Convert magnitude to dB
    magnitude = 2.0 * np.abs(fft_result) / np.sum(window)

    magnitude_db = 20 * np.log10(
        np.maximum(magnitude, 1e-10)
    )

    return frequencies, magnitude_db


def plot_frequency_domain(
    generated_audio,
    reference_audio,
    generated_sr,
    reference_sr,
    generated_channels=None
):

    fig, axes = plt.subplots(
        5, 1,
        figsize=(14, 18)
    )

    fig.suptitle(
        "Frequency Domain Analysis",
        fontsize=16
    )

    channel_info = [
        ("channel_5", "Channel 5 - Square Wave"),
        ("channel_6", "Channel 6 - Square Wave"),
        ("channel_8", "Channel 8 - Noise")
    ]

    # Individual channel FFT
    if generated_channels is not None:

        for i, (key, title) in enumerate(channel_info):

            channel = np.asarray(
                generated_channels[key]
            ).flatten()

            frequencies, magnitude_db = calculate_fft(
                channel,
                generated_sr
            )

            axes[i].plot(
                frequencies,
                magnitude_db
            )

            axes[i].set_title(title)
            axes[i].set_xlabel("Frequency (Hz)")
            axes[i].set_ylabel("Magnitude (dB)")
            axes[i].grid(True)

        # Square waves only: CH5 + CH6
        square_waves = (
            np.asarray(generated_channels["channel_5"])
            + np.asarray(generated_channels["channel_6"])
        )

        frequencies, magnitude_db = calculate_fft(
            square_waves,
            generated_sr
        )

        axes[3].plot(
            frequencies,
            magnitude_db
        )

        axes[3].set_title("Square Waves Only - CH5 + CH6")
        axes[3].set_xlabel("Frequency (Hz)")
        axes[3].set_ylabel("Magnitude (dB)")
        axes[3].grid(True)

    # Generated vs Reference
    gen_freq, gen_db = calculate_fft(
        generated_audio,
        generated_sr
    )

    ref_freq, ref_db = calculate_fft(
        reference_audio,
        reference_sr
    )

    axes[4].plot(
        gen_freq,
        gen_db,
        label="Generated Cry"
    )

    axes[4].plot(
        ref_freq,
        ref_db,
        label="Reference Cry",
        alpha=0.7
    )

    max_frequency = min(
        generated_sr / 2,
        reference_sr / 2
    )

    axes[4].set_xlim(0, max_frequency)

    axes[4].set_title("Generated vs Reference")
    axes[4].set_xlabel("Frequency (Hz)")
    axes[4].set_ylabel("Magnitude (dB)")
    axes[4].legend()
    axes[4].grid(True)

    fig.tight_layout()

    return fig