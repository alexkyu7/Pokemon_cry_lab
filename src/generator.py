"""

Reconstructs Gen I cries from the sound-command data in pret/pokered,
using the same synthesis approach as the Gen 1 Cry Synthesizer
(https://ardean.github.io/pokemon-gen1-cry-synthesizer/):

- Synthesized tick-by-tick at 1,048,576 Hz (the Game Boy APU base rate)
- DAC is NOT emulated: waveforms are strictly digital (levels 0..15)
- Resampled to 48,000 Hz and exported as unsigned 8-bit PCM WAV
- DC removed, then a gentle high-pass and low-pass; both adjustable

Source-derived data:
- Base cry: SFX_CRY_0F (shared by Bulbasaur, Ivysaur, Venusaur)
- Per-Pokémon `mon_cry <base>, <pitch>, <length>` lines from data/pokemon/cries.asm
- CH5 / CH6: square_note sequences and duty-cycle patterns
- CH8: noise_note sequence

Run:
    python generator.py --pokemon bulbasaur
    python generator.py --pokemon ivysaur
    python generator.py --pokemon venusaur
    python generator.py --pokemon all

Outputs (per Pokémon):
    <pokemon>_cry.wav        (48 kHz, unsigned 8-bit)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy.signal import butter, decimate, resample_poly, sosfiltfilt

#setup

TICK_RATE = 1_048_576          # synthesis rate (2^20 Hz)
OUTPUT_RATE = 48_000           # resampled output rate

HIGHPASS_HZ = 50.0            # tuned preset: removes low-frequency rumble
LOWPASS_HZ = 5000.0           # tuned preset: tames upper harmonics
RESAMPLER = "antialias"       # "antialias" (polyphase FIR) or "box" (old)

FRAME_RATE = 60.0              
DEFAULT_SFX_TEMPO = 0x0100
SFX_NOTE_SPEED = 1
ENVELOPE_TICKS = TICK_RATE // 64   # envelope clocked at 64 Hz

# How the cry pitch modifier is combined with a note's frequency register.
# The exact pokered behaviour is unverified, so several candidates are offered:
#   wrap11            16-bit add, keep low 11 bits (carry into high bits, wraps)
#   low_byte_wrap     add to the low byte only, no carry (high 3 bits kept)
#   low_byte_saturate add to the low byte only, clamp to 0xFF on overflow
#   saturate11        16-bit add, clamp to 2047
#   subtract11        subtract instead of add, keep low 11 bits
PITCH_MODIFIER_MODES = (
    "wrap11",
    "low_byte_wrap",
    "low_byte_saturate",
    "saturate11",
    "subtract11",
)
PITCH_MODIFIER_MODE = "wrap11"


# base cry(only bulbasaur and its evolution)

BASE_CRIES = {
    "SFX_CRY_0F": {
        "ch5_duty": (3, 3, 0, 1),   # 0xF1
        "ch6_duty": (3, 0, 3, 0),   # 0xCC
        # square_note(length, volume, fade, frequency)
        "ch5_notes": [
            (4, 15, 7, 1984),
            (12, 14, 6, 1986),
            (6, 11, 5, 1664),
            (4, 12, 4, 1648),
            (4, 11, 5, 1632),
            (8, 12, 1, 1600),
        ],
        "ch6_notes": [
            (3, 12, 7, 1921),
            (12, 11, 6, 1920),
            (6, 10, 5, 1601),
            (4, 12, 4, 1586),
            (6, 11, 5, 1569),
            (8, 10, 1, 1538),
        ],
        # noise_note(length, volume, fade, NR43)
        "ch8_notes": [
            (3, 14, 4, 60),
            (12, 13, 6, 44),
            (4, 14, 4, 60),
            (8, 11, 7, 92),
            (15, 12, 2, 93),
        ],
    },
}

POKEMON = {
    "bulbasaur": {"label": "Bulbasaur", "base_cry": "SFX_CRY_0F",
                  "pitch_modifier": 0x80, "length_modifier": 0x01},
    "ivysaur":   {"label": "Ivysaur",   "base_cry": "SFX_CRY_0F",
                  "pitch_modifier": 0x20, "length_modifier": 0x80},
    "venusaur":  {"label": "Venusaur",  "base_cry": "SFX_CRY_0F",
                  "pitch_modifier": 0x00, "length_modifier": 0xC0},
    "pikachu": { "label": "Pikachu", "base_cry": "SFX_CRY_0F",
                "pitch_modifier": 0xEE, "length_modifier": 0x01}
}
DEFAULT_POKEMON = "bulbasaur"


def get_cry_config(pokemon: str) -> dict:
    """Merge a Pokémon's mon_cry entry with its base cry's channel data."""
    entry = POKEMON[pokemon]
    return {**BASE_CRIES[entry["base_cry"]], **entry}


# 8-step pulse duty waveforms (index = duty value 0..3: 12.5%, 25%, 50%, 75%)
DUTY_WAVES = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 0],
    ],
    dtype=np.float64,
)


# helper functions for decoding and encoding the sound-command data
def decode_envelope(volume: int, fade: int) -> tuple[int, bool, int]:
    """Return (initial_volume, increase, period). Positive fade = decrease."""
    if not 0 <= volume <= 15:
        raise ValueError("volume must be in [0, 15]")
    if not -7 <= fade <= 7:
        raise ValueError("fade must be in [-7, 7]")
    return volume, fade < 0, abs(fade)


def encode_envelope_byte(volume: int, fade: int) -> int:
    vol, increase, period = decode_envelope(volume, fade)
    return (vol << 4) | (0b1000 if increase else 0) | period


def pack_duty_pattern(pattern: Iterable[int]) -> int:
    values = tuple(pattern)
    if len(values) != 4 or any(v not in range(4) for v in values):
        raise ValueError("duty pattern must contain four values in [0, 3]")
    packed = 0
    for index, value in enumerate(values):
        packed |= value << (6 - 2 * index)
    return packed


def rotate_duty_pattern(packed_pattern: int) -> int:
    """Rotate the four 2-bit duty entries left by one entry."""
    return ((packed_pattern << 2) | (packed_pattern >> 6)) & 0xFF


def apply_frequency_modifier(
    register_value: int,
    modifier: int,
    mode: str = PITCH_MODIFIER_MODE,
) -> int:
    """Return the 11-bit pulse period after applying the pitch modifier."""
    if mode == "wrap11":
        return (register_value + modifier) & 0x07FF
    if mode == "low_byte_wrap":
        low = ((register_value & 0xFF) + modifier) & 0xFF
        return (register_value & 0x0700) | low
    if mode == "low_byte_saturate":
        low = min((register_value & 0xFF) + modifier, 0xFF)
        return (register_value & 0x0700) | low
    if mode == "saturate11":
        return min(register_value + modifier, 0x07FF)
    if mode == "subtract11":
        return (register_value - modifier) & 0x07FF
    raise ValueError(f"unknown pitch modifier mode: {mode}")


def square_frequency(period: int) -> float:
    return 131_072.0 / (2048 - period)


def calculate_note_frames(
    length_command: int,
    tempo: int,
    fractional_remainder: int = 0,
    note_speed: int = SFX_NOTE_SPEED,
) -> tuple[int, int]:
    """pokered's 8.8 fixed-point note delay: returns (frames, new remainder)."""
    if not 0 <= length_command <= 15:
        raise ValueError("length command must be in [0, 15]")
    total = fractional_remainder + (length_command + 1) * note_speed * tempo
    return max(1, total >> 8), total & 0xFF


def get_channel_tempos(length_modifier: int) -> tuple[int, int]:
    """(tonal channel tempo, noise channel tempo)."""
    return 0x80 + length_modifier, DEFAULT_SFX_TEMPO


def build_note_frame_lengths(notes, tempo, note_speed: int = SFX_NOTE_SPEED) -> list[int]:
    remainder = 0
    out = []
    for length, *_ in notes:
        frames, remainder = calculate_note_frames(length, tempo, remainder, note_speed)
        out.append(frames)
    return out


def frame_to_tick(frame: int) -> int:
    """First synthesis tick of a given engine frame."""
    return int(round(frame * TICK_RATE / FRAME_RATE))


# ---------------------------------------------------------------------------
# Envelope and waveform synthesis (all at TICK_RATE, digital 0..15)
# ---------------------------------------------------------------------------

def make_envelope_levels(tick_count: int, volume: int, fade: int) -> np.ndarray:
    """4-bit digital envelope; one step every `period` x 64 Hz clocks."""
    initial, increase, period = decode_envelope(volume, fade)
    if period == 0:
        return np.full(tick_count, float(initial))
    steps = np.arange(tick_count, dtype=np.int64) // (period * ENVELOPE_TICKS)
    levels = initial + (steps if increase else -steps)
    return np.clip(levels, 0, 15).astype(np.float64)


def generate_square_channel(
    notes,
    duty_pattern,
    tempo: int,
    pitch_modifier: int,
    note_speed: int = SFX_NOTE_SPEED,
    pitch_mode: str = PITCH_MODIFIER_MODE,
) -> np.ndarray:
    """Pulse channel: 8-step duty waveform, duty rotated every engine frame."""
    packed = pack_duty_pattern(duty_pattern)
    current_duty = (packed >> 6) & 0b11
    remainder = 0
    frame_cursor = 0
    segments = []

    for length, volume, fade, frequency_register in notes:
        frames, remainder = calculate_note_frames(length, tempo, remainder, note_speed)
        bounds = [frame_to_tick(frame_cursor + f) for f in range(frames + 1)]
        frame_cursor += frames
        frame_ticks = np.diff(bounds)
        tick_count = int(frame_ticks.sum())

        # duty value for every tick, advancing the rotation once per frame
        duties = []
        for f in range(frames):
            duties.append(current_duty)
            if f < frames - 1:
                packed = rotate_duty_pattern(packed)
                current_duty = (packed >> 6) & 0b11
        duty_per_tick = np.repeat(np.array(duties, dtype=np.int64), frame_ticks)

        period = apply_frequency_modifier(frequency_register, pitch_modifier, pitch_mode)
        ticks_per_step = 2048 - period          # one of 8 duty steps
        n = np.arange(tick_count, dtype=np.int64)
        step = (n // ticks_per_step) % 8

        wave = DUTY_WAVES[duty_per_tick, step]
        segments.append(wave * make_envelope_levels(tick_count, volume, fade))

    return np.concatenate(segments) if segments else np.array([], dtype=np.float64)


def decode_nr43(nr43: int) -> tuple[float, bool, int, int]:
    shift = (nr43 >> 4) & 0x0F
    width_7 = bool(nr43 & 0x08)
    code = nr43 & 0x07
    divisor = 0.5 if code == 0 else float(code)
    return 524_288.0 / (divisor * 2 ** (shift + 1)), width_7, shift, code


def noise_clock_ticks(nr43: int) -> int:
    """Synthesis ticks between LFSR clocks."""
    shift = (nr43 >> 4) & 0x0F
    code = nr43 & 0x07
    base = 2 if code == 0 else 4 * code
    return base << shift


def generate_noise_note(nr43: int, volume: int, fade: int, tick_count: int,
                        noise_mode: str = "15bit") -> np.ndarray:
    """noise_mode: 'data' follows NR43 bit 3; '7bit'/'15bit' force the LFSR width."""
    width_7 = bool(nr43 & 0x08) if noise_mode == "data" else noise_mode == "7bit"
    ticks_per_clock = noise_clock_ticks(nr43)
    clocks = -(-tick_count // ticks_per_clock)

    lfsr = 0x7FFF
    bits = np.empty(clocks, dtype=np.float64)
    for i in range(clocks):
        bits[i] = 1.0 if (lfsr & 1) == 0 else 0.0   # output is inverted bit 0
        xor_bit = (lfsr ^ (lfsr >> 1)) & 1
        lfsr = (lfsr >> 1) | (xor_bit << 14)
        if width_7:
            lfsr = (lfsr & ~(1 << 6)) | (xor_bit << 6)

    wave = np.repeat(bits, ticks_per_clock)[:tick_count]
    return wave * make_envelope_levels(tick_count, volume, fade)


def generate_noise_channel(notes, tempo: int, note_speed: int = SFX_NOTE_SPEED,
                           noise_mode: str = "15bit") -> np.ndarray:
    remainder = 0
    frame_cursor = 0
    segments = []
    for length, volume, fade, nr43 in notes:
        frames, remainder = calculate_note_frames(length, tempo, remainder, note_speed)
        start = frame_to_tick(frame_cursor)
        frame_cursor += frames
        tick_count = frame_to_tick(frame_cursor) - start
        segments.append(generate_noise_note(nr43, volume, fade, tick_count, noise_mode))
    return np.concatenate(segments) if segments else np.array([], dtype=np.float64)


# resample and filtering

def resample_box(signal: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Area-averaging resample (box filter) from src_rate to dst_rate."""
    if signal.size == 0:
        return signal
    out_len = int(round(len(signal) * dst_rate / src_rate))
    cumulative = np.concatenate(([0.0], np.cumsum(signal)))
    edges = np.linspace(0, len(signal), out_len + 1)
    integral = np.interp(edges, np.arange(len(cumulative)), cumulative)
    return np.diff(integral) / np.diff(edges)


def resample_antialias(signal: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Anti-aliased resample 1,048,576 Hz -> 48,000 Hz.

    Two FIR decimate-by-4 stages (-> 65,536 Hz), then a polyphase 375/512 stage.
    """
    if src_rate != TICK_RATE or dst_rate != 48_000:
        return resample_box(signal, src_rate, dst_rate)
    x = decimate(signal, 4, ftype="fir", zero_phase=True)
    x = decimate(x, 4, ftype="fir", zero_phase=True)          # 65,536 Hz
    return resample_poly(x, 375, 512)                          # 48,000 Hz


def apply_output_filters(audio: np.ndarray, sample_rate: int,
                         highpass_hz: float, lowpass_hz: float) -> np.ndarray:
    """Zero-phase Butterworth high-pass / low-pass (0 disables either)."""
    if highpass_hz > 0:
        sos = butter(2, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
        audio = sosfiltfilt(sos, audio)
    if lowpass_hz > 0 and lowpass_hz < sample_rate / 2:
        sos = butter(2, lowpass_hz, btype="lowpass", fs=sample_rate, output="sos")
        audio = sosfiltfilt(sos, audio)
    return audio



def generate_cry(
    pokemon: str = DEFAULT_POKEMON,
    pitch_mode: str = PITCH_MODIFIER_MODE,
    highpass_hz: float = HIGHPASS_HZ,
    lowpass_hz: float = LOWPASS_HZ,
    resampler: str = RESAMPLER,
    noise_mode: str = "15bit",
    noise_gain: float = 1.0,
    noise_highpass_hz: float = 250.0,
    return_channels: bool = False,
):
    cfg = get_cry_config(pokemon)
    pitch_modifier = cfg["pitch_modifier"]
    tonal_tempo, noise_tempo = get_channel_tempos(cfg["length_modifier"])

    # Generate individual channels
    ch5 = generate_square_channel(
        cfg["ch5_notes"], cfg["ch5_duty"], tonal_tempo,
        pitch_modifier, pitch_mode=pitch_mode
    )

    ch6 = generate_square_channel(
        cfg["ch6_notes"], cfg["ch6_duty"], tonal_tempo,
        pitch_modifier, pitch_mode=pitch_mode
    )

    ch8 = generate_noise_channel(
        cfg["ch8_notes"], noise_tempo,
        noise_mode=noise_mode
    ) * noise_gain

    # Match channel lengths
    length = max(len(ch5), len(ch6), len(ch8))

    def padded(ch):
        out = np.zeros(length, dtype=np.float64)
        out[:len(ch)] = ch
        return out

    ch5 = padded(ch5)
    ch6 = padded(ch6)
    ch8 = padded(ch8)

    resample = resample_box if resampler == "box" else resample_antialias

    # Resample each channel independently
    ch5_48 = resample(ch5 - ch5.mean(), TICK_RATE, OUTPUT_RATE)
    ch6_48 = resample(ch6 - ch6.mean(), TICK_RATE, OUTPUT_RATE)
    ch8_48 = resample(ch8 - ch8.mean(), TICK_RATE, OUTPUT_RATE)

    # Noise-specific high-pass
    if noise_highpass_hz > 0:
        ch8_48 = apply_output_filters(
            ch8_48, OUTPUT_RATE, noise_highpass_hz, 0.0
        )

    # Match lengths after resampling
    n = min(len(ch5_48), len(ch6_48), len(ch8_48))

    ch5_48 = ch5_48[:n]
    ch6_48 = ch6_48[:n]
    ch8_48 = ch8_48[:n]

    # Apply global output filters to each channel
    ch5_filtered = apply_output_filters(
        ch5_48.copy(), OUTPUT_RATE, highpass_hz, lowpass_hz
    )

    ch6_filtered = apply_output_filters(
        ch6_48.copy(), OUTPUT_RATE, highpass_hz, lowpass_hz
    )

    ch8_filtered = apply_output_filters(
        ch8_48.copy(), OUTPUT_RATE, highpass_hz, lowpass_hz
    )

    # Mix channels
    audio = ch5_filtered + ch6_filtered + ch8_filtered

    # Shared normalization preserves relative channel levels
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    scale = 0.95 / peak if peak > 0 else 1.0

    audio *= scale

    if return_channels:
        return {
            "channel_5": ch5_filtered * scale,
            "channel_6": ch6_filtered * scale,
            "channel_8": ch8_filtered * scale,
            "combined": audio,
        }

    return audio

def write_unsigned_8bit_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write DC-free [-1, 1] samples as unsigned 8-bit PCM (0.0 -> byte 128)."""
    sf.write(path, np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_U8")

# def print_source_decode_summary(pokemon: str) -> None:
#     cfg = get_cry_config(pokemon)
#     tonal_tempo, noise_tempo = get_channel_tempos(cfg["length_modifier"])
#     ch5, ch6, ch8 = cfg["ch5_notes"], cfg["ch6_notes"], cfg["ch8_notes"]
#     title = f"Pokémon Cry Lab — {cfg['label']} source decode"
#     print(title)
#     print("-" * len(title))
#     print(f"Base cry:          {cfg['base_cry']}")
#     print(f"Pitch modifier:    0x{cfg['pitch_modifier']:02X}")
#     print(f"Length modifier:   0x{cfg['length_modifier']:02X}  (tonal tempo 0x{tonal_tempo:03X})")
#     print(f"CH5 duty pattern:  {cfg['ch5_duty']} (0x{pack_duty_pattern(cfg['ch5_duty']):02X})")
#     print(f"CH6 duty pattern:  {cfg['ch6_duty']} (0x{pack_duty_pattern(cfg['ch6_duty']):02X})")
#     print(f"CH5 envelope byte: 0x{encode_envelope_byte(ch5[0][1], ch5[0][2]):02X}")
#     print("CH5 note frames:   ", build_note_frame_lengths(ch5, tonal_tempo))
#     print("CH6 note frames:   ", build_note_frame_lengths(ch6, tonal_tempo))
#     print("CH8 note frames:   ", build_note_frame_lengths(ch8, noise_tempo))
#     hz, mode7, shift, divisor = decode_nr43(ch8[0][3])
#     print(f"  -> noise {hz:.2f} Hz, {'7-bit' if mode7 else '15-bit'} LFSR, "
#           f"shift={shift}, divisor_code={divisor}")
#     print()

# def print_pitch_mode_table(pokemon: str) -> None:
#     """Show each channel's note frequencies (Hz) under every modifier mode."""
#     cfg = get_cry_config(pokemon)
#     pitch = cfg["pitch_modifier"]
#     print("Pitch modifier candidates (square-wave Hz per note)")
#     for name, notes in (("CH5", cfg["ch5_notes"]), ("CH6", cfg["ch6_notes"])):
#         for mode in PITCH_MODIFIER_MODES:
#             freqs = [
#                 square_frequency(apply_frequency_modifier(n[3], pitch, mode))
#                 for n in notes
#             ]
#             print(f"  {name} {mode:<18}", " ".join(f"{f:7.1f}" for f in freqs))
#     print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gen I Pokémon cry generator"
    )

    parser.add_argument(
        "--pokemon",
        choices=tuple(POKEMON) + ("all",),
        default=DEFAULT_POKEMON,
        help="Which Pokémon cry to generate (default: %(default)s)"
    )

    parser.add_argument(
        "--pitch-mode",
        default=PITCH_MODIFIER_MODE,
        choices=PITCH_MODIFIER_MODES + ("all",),
        help="How the pitch modifier is applied"
    )

    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=HIGHPASS_HZ,
        help="High-pass cutoff in Hz, 0 = off"
    )

    parser.add_argument(
        "--lowpass-hz",
        type=float,
        default=LOWPASS_HZ,
        help="Low-pass cutoff in Hz, 0 = off"
    )

    parser.add_argument(
        "--resampler",
        choices=("antialias", "box"),
        default=RESAMPLER,
        help="Resampling method"
    )

    parser.add_argument(
        "--noise-mode",
        choices=("data", "7bit", "15bit"),
        default="15bit",
        help="Noise LFSR width"
    )

    parser.add_argument(
        "--noise-highpass-hz",
        type=float,
        default=250.0,
        help="Noise channel high-pass cutoff"
    )

    parser.add_argument(
        "--noise-gain",
        type=float,
        default=1.0,
        help="Noise channel volume multiplier"
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    names = tuple(POKEMON) if args.pokemon == "all" else (args.pokemon,)

    modes = (
        PITCH_MODIFIER_MODES
        if args.pitch_mode == "all"
        else (args.pitch_mode,)
    )

    for name in names:
        label = POKEMON[name]["label"]

        for mode in modes:

            cry = generate_cry(
                name,
                mode,
                args.highpass_hz,
                args.lowpass_hz,
                args.resampler,
                args.noise_mode,
                args.noise_gain,
                args.noise_highpass_hz
            )

            suffix = f"_{mode}" if args.pitch_mode == "all" else ""

            wav_path = Path(f"{name}_cry{suffix}.wav")

            write_unsigned_8bit_wav(
                wav_path,
                cry,
                OUTPUT_RATE
            )

            print(
                f"[{label}/{mode}] Generated: {wav_path.resolve()} "
                f"({len(cry) / OUTPUT_RATE:.3f} seconds)"
            )

    print("\nGeneration completed.")
    print("Format: 48000 Hz unsigned 8-bit PCM")
    print("Synthesis rate: 1048576 Hz")
    print(f"Noise mode: {args.noise_mode}")
    print(
        f"Filters: HPF={args.highpass_hz:g} Hz, "
        f"LPF={args.lowpass_hz:g} Hz"
    )
    print(f"Resampler: {args.resampler}")