import numpy as np
import matplotlib.pyplot as plt


def plot_time_domain(
    generated_audio,
    reference_audio,
    generated_sr,
    reference_sr,
    generated_channels=None
):
    generated = np.asarray(generated_audio).flatten()
    reference = np.asarray(reference_audio).flatten()

    generated_time = np.arange(len(generated)) / generated_sr
    reference_time = np.arange(len(reference)) / reference_sr

    if generated_channels is not None:
        fig, axes = plt.subplots(
            5, 1,
            figsize=(14, 16)
        )

        channel_info = [
            ("channel_5", "Channel 5 - Square Wave"),
            ("channel_6", "Channel 6 - Square Wave"),
            ("channel_8", "Channel 8 - Noise"),
        ]

        channel_data = {}

        # Individual channel plots
        for ax, (key, title) in zip(axes[:3], channel_info):
            channel = np.asarray(
                generated_channels[key]
            ).flatten()

            channel_data[key] = channel

            time_axis = np.arange(len(channel)) / generated_sr

            ax.plot(
                time_axis,
                channel,
                linewidth=0.6,
                alpha=0.85
            )

            ax.set_title(title)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)

        # Square waves only (Channel 5 + Channel 6)
        square_length = min(
            len(channel_data["channel_5"]),
            len(channel_data["channel_6"])
        )

        square_waves = (
            channel_data["channel_5"][:square_length]
            + channel_data["channel_6"][:square_length]
        )

        square_time = np.arange(square_length) / generated_sr

        axes[3].plot(
            square_time,
            square_waves,
            color="orange",
            linewidth=0.7
        )

        axes[3].set_title(
            "Square Waves Only - Channel 5 + Channel 6"
        )

        axes[3].set_xlabel("Time (seconds)")
        axes[3].set_ylabel("Amplitude")
        axes[3].grid(True, alpha=0.3)

        comparison_ax = axes[4]

    else:
        fig, comparison_ax = plt.subplots(
            figsize=(14, 5)
        )

    # Combined comparison
    comparison_ax.plot(
        generated_time,
        generated,
        label="Generated Cry (Square + Noise)",
        alpha=0.8,
        linewidth=0.7
    )

    comparison_ax.plot(
        reference_time,
        reference,
        label="Reference Cry",
        alpha=0.7,
        linewidth=0.7
    )

    comparison_ax.set_title(
        "Combined Cry - Time Domain Comparison"
    )

    comparison_ax.set_xlabel("Time (seconds)")
    comparison_ax.set_ylabel("Amplitude")
    comparison_ax.legend()
    comparison_ax.grid(True, alpha=0.3)

    fig.tight_layout()

    return fig