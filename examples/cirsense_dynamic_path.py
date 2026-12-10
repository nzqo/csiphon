"""Read out a moving body's path, the way CIRSense does (Kong et al.).

Every packet of commodity CSI carries its own timing offset and carrier phase, so
the delay of every path jumps from packet to packet. CIRSense removes that in two
steps, both of which are csiphon steps:

1. `DominantPathAlignment` (Domino) moves the strongest path of every packet to
   delay 0 with amplitude 1, which cancels the offsets.
2. `DynamicPathAlignment` (Dylign) then picks the delay whose value varies most over
   the recording, which is the path off the moving body, and returns it.

The synthetic scene below has a strong static path and a weak path that turns at
5 Hz, and every packet gets random offsets. The Doppler of the output shows the 5 Hz.

Runs with the base (numpy-only) install, no optional extras required.
"""

import numpy as np

from csiphon import AcquisitionProfile, Pipeline
from csiphon.steps import (
    ChannelImpulseResponse,
    DominantPathAlignment,
    DynamicPathAlignment,
)

RATE_HZ = 100.0
DOPPLER_HZ = 5.0
N_PACKETS = 400

# A 40 MHz capture: 114 used subcarriers around the DC subcarrier, 128-point FFT.
SUBCARRIER_INDICES = tuple(range(-58, -1)) + tuple(range(2, 59))
FFT_SIZE = 128


def synthetic_recording(profile: AcquisitionProfile) -> np.ndarray:
    """A static path at tap 0 and a weak moving one at tap 3.4, with packet offsets."""

    rng = np.random.default_rng(0)
    indices = np.asarray(SUBCARRIER_INDICES, dtype=float)[None, :]
    times = np.arange(N_PACKETS) / RATE_HZ

    # A path of delay d taps (here fractional) looks like exp(-2j pi k d / N).
    static = np.exp(-2j * np.pi * indices * 0.0 / FFT_SIZE)
    moving_amplitude = 0.3 * np.exp(2j * np.pi * DOPPLER_HZ * times)[:, None]
    moving = moving_amplitude * np.exp(-2j * np.pi * indices * 3.4 / FFT_SIZE)

    # Per-packet timing offset (a delay) and carrier phase, the hardware's mess.
    offset_taps = rng.uniform(-2.0, 2.0, N_PACKETS)[:, None]
    carrier = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, N_PACKETS))[:, None]
    packets = (static + moving) * np.exp(-2j * np.pi * indices * offset_taps / FFT_SIZE)
    return (packets * carrier).reshape(N_PACKETS, profile.n_rx_antennas, -1)


def main() -> None:
    """Align the packets, read out the moving path, and print its Doppler."""

    profile = AcquisitionProfile(
        n_rx_antennas=1,
        subcarrier_indices=SUBCARRIER_INDICES,
        sampling_rate_hz=RATE_HZ,
    )
    csi = synthetic_recording(profile)
    signal = profile.raw_signal(csi, np.arange(N_PACKETS) / RATE_HZ)

    pipeline = Pipeline().then(DominantPathAlignment()).then(DynamicPathAlignment())
    compiled = pipeline.compile(profile)
    print(compiled.describe())

    moving_path = compiled.pour(signal).single().values.reshape(N_PACKETS)
    spectrum = np.abs(np.fft.fft(moving_path - moving_path.mean()))
    frequencies = np.fft.fftfreq(N_PACKETS, d=1.0 / RATE_HZ)
    print(f"\nstrongest Doppler: {frequencies[spectrum.argmax()]:.1f} Hz")

    # The aligned CIR itself is available too: put ChannelImpulseResponse after the
    # alignment. Tap 0 is the dominant path, so it is 1 in every packet.
    cir_pipeline = (
        Pipeline()
        .then(DominantPathAlignment())
        .then(ChannelImpulseResponse(first_tap=-30, num_taps=60, ridge=1e-2))
    )
    cir = cir_pipeline.compile(profile).pour(signal).single()
    print("cleaned CIR:", cir.values.shape, cir.layout.describe_axes())


if __name__ == "__main__":
    main()
