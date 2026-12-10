"""DominantPathAlignment and DynamicPathAlignment follow CIRSense (Kong et al.)."""

import numpy as np
import pytest
from conftest import stream_in_chunks

from csiphon import (
    AcquisitionProfile,
    Axis,
    AxisName,
    Layout,
    Pipeline,
    Signal,
    create_signal,
)
from csiphon.core.errors import CompileError
from csiphon.pipeline.step import Step
from csiphon.steps import (
    ChannelImpulseResponse,
    DominantPathAlignment,
    DynamicPathAlignment,
)

# A 40 MHz layout: 114 used subcarriers with a gap around the DC subcarrier.
_INDICES = np.asarray(tuple(range(-58, -1)) + tuple(range(2, 59)), dtype=float)
_NFFT = 128
_RATE_HZ = 100.0
_PACKETS = 200


def _profile(n_rx_antennas: int = 1) -> AcquisitionProfile:
    return AcquisitionProfile(
        subcarrier_indices=tuple(int(k) for k in _INDICES),
        n_rx_antennas=n_rx_antennas,
        sampling_rate_hz=_RATE_HZ,
    )


def _path(
    delay_taps: float | np.ndarray, amplitude: complex | np.ndarray = 1.0
) -> np.ndarray:
    """What a path looks like across the subcarriers, as (packets, subcarriers).

    The delay is in taps (DFT bins) and may differ per packet. The amplitude may be
    a complex number per packet, so a path can move.
    """

    delay = np.atleast_1d(delay_taps)[:, None]
    amplitude = np.atleast_1d(amplitude)[:, None]
    return amplitude * np.exp(-2j * np.pi * _INDICES[None, :] * delay / _NFFT)


def _with_timing_offsets(csi: np.ndarray, seed: int = 0) -> np.ndarray:
    """Give every packet its own timing offset and carrier phase, like hardware.

    The offsets are multiples of the default shift step, so the alignment can undo
    them exactly.
    """

    rng = np.random.default_rng(seed)
    delays = rng.integers(-40, 40, len(csi)) * 0.05
    phases = rng.uniform(0.0, 2.0 * np.pi, len(csi))
    ramps = np.exp(-2j * np.pi * _INDICES[None, :] * delays[:, None] / _NFFT)
    return csi * ramps * np.exp(1j * phases)[:, None]


def _signal(csi: np.ndarray, profile: AcquisitionProfile | None = None) -> Signal:
    """Wrap (packets, antennas, subcarriers) CSI as a raw signal."""

    profile = profile or _profile()
    return profile.raw_signal(csi, np.arange(len(csi)) / _RATE_HZ)


def _run(
    step: Step, csi: np.ndarray, profile: AcquisitionProfile | None = None
) -> Signal:
    """Run one step on (packets, antennas, subcarriers) CSI and return the signal."""

    profile = profile or _profile()
    compiled = Pipeline().then(step).compile(profile)
    return compiled.pour(_signal(csi, profile)).single()


def _moving_scene(doppler_hz: float, seed: int = 0) -> np.ndarray:
    """A strong static path at tap 0 and a weak moving one at tap 3.4, with timing
    offsets on every packet. Returns (packets, 1, subcarriers)."""

    times = np.arange(_PACKETS) / _RATE_HZ
    moving = 0.3 * np.exp(2j * np.pi * doppler_hz * times)
    csi = _path(0.0) + _path(3.4, moving)
    return _with_timing_offsets(csi, seed)[:, None, :]


def _peak_frequency_hz(series: np.ndarray) -> float:
    """The frequency of the strongest component of a complex series, without DC."""

    spectrum = np.abs(np.fft.fft(series - series.mean()))
    frequencies = np.fft.fftfreq(len(series), d=1.0 / _RATE_HZ)
    return float(frequencies[spectrum.argmax()])


# --- Reference implementations -------------------------------------------------
# Plain loops over packets and candidate shifts that follow the equations of the
# paper. The steps compute the same by matrix products, so they must agree.


def _reference_estimator(first_tap: int, num_taps: int) -> np.ndarray:
    """The least-squares CIR estimator over taps first_tap.. (CIRSense Eq. 5)."""

    taps = np.arange(first_tap, first_tap + num_taps, dtype=float)
    forward = np.exp(-2j * np.pi * np.outer(_INDICES, taps) / _NFFT) / np.sqrt(_NFFT)
    return np.linalg.pinv(forward)


def _shift(vector: np.ndarray, taps: float) -> np.ndarray:
    """Move every path `taps` earlier with a phase ramp over the subcarriers."""

    return vector * np.exp(2j * np.pi * _INDICES * taps / _NFFT)


def _reference_domino(csi: np.ndarray, first_tap: int, num_taps: int) -> np.ndarray:
    """Eq. 7 and 8: per packet, the shift that maximizes |tap 0|, applied, then
    normalized by tap 0. Input and output are (packets, subcarriers)."""

    tap_zero = _reference_estimator(first_tap, num_taps)[-first_tap]
    shifts = np.arange(-240, 241) * 0.05
    aligned = np.empty_like(csi)
    for packet, vector in enumerate(csi):
        magnitudes = [abs(tap_zero @ _shift(vector, shift)) for shift in shifts]
        best = _shift(vector, shifts[int(np.argmax(magnitudes))])
        aligned[packet] = best / (tap_zero @ best)
    return aligned


def _reference_dylign(csi: np.ndarray, first_tap: int, num_taps: int) -> np.ndarray:
    """Eq. 9 and 10 for one channel: the tap with the largest variance over time,
    then the fractional shift that maximizes it. Input is (packets, subcarriers)."""

    estimator = _reference_estimator(first_tap, num_taps)
    strongest_tap = np.argmax(np.var(csi @ estimator.T, axis=0))
    best_series, best_variance = None, -1.0
    for shift in np.arange(-10, 11) * 0.05:
        shifted = csi * np.exp(2j * np.pi * _INDICES * shift / _NFFT)
        series = shifted @ estimator[strongest_tap]
        if np.var(series) > best_variance:
            best_series, best_variance = series, np.var(series)
    return best_series


def _noisy_multipath(seed: int) -> np.ndarray:
    """Packets of three paths, one of them moving, with timing offsets and noise.
    Returns (packets, subcarriers)."""

    rng = np.random.default_rng(seed)
    times = np.arange(60) / _RATE_HZ
    csi = (
        _path(0.0, 1.0)
        + _path(1.7, 0.5 * np.exp(1j * 0.3))
        + _path(3.4, 0.3 * np.exp(2j * np.pi * 5.0 * times))
    )
    noise = rng.standard_normal(csi.shape) + 1j * rng.standard_normal(csi.shape)
    return _with_timing_offsets(csi + 0.01 * noise, seed)


def test_dominant_path_alignment_matches_the_equations() -> None:
    """The step agrees with a direct loop over packets and shifts (Eq. 7 and 8)."""

    csi = _noisy_multipath(seed=5)
    step = DominantPathAlignment(first_tap=-8, num_taps=20, ridge=0.0)

    aligned = _run(step, csi[:, None]).values.reshape(csi.shape)

    np.testing.assert_allclose(aligned, _reference_domino(csi, -8, 20), atol=1e-9)


@pytest.mark.parametrize("step_type", [DominantPathAlignment, DynamicPathAlignment])
def test_defaults_are_the_fit_of_the_cirsense_notebook(step_type: type[Step]) -> None:
    """The defaults fit taps -30..29 with ridge 1e-2, the setting the method was
    validated with."""

    step = step_type()

    assert (step.first_tap, step.num_taps, step.ridge) == (-30, 60, 1e-2)


def test_dominant_path_alignment_undoes_the_timing_offset() -> None:
    """Packets that differ only by a timing offset and carrier phase come out
    identical: the aligned CSI holds only what the offsets did not touch."""

    clean = np.repeat(_noisy_multipath(seed=6)[:1], 40, axis=0)
    shifted = _with_timing_offsets(clean, seed=9)

    aligned = _run(DominantPathAlignment(), shifted[:, None]).values
    aligned = aligned.reshape(shifted.shape)

    assert np.abs(aligned - aligned[0]).max() < 1e-6


def test_dynamic_path_alignment_matches_the_equations() -> None:
    """The step agrees with a direct computation of Eq. 9 and 10. It reaches the
    same without building the CIR of every packet, from the covariance of the CSI,
    so this guards that shortcut."""

    aligned = _reference_domino(_noisy_multipath(seed=7), -8, 20)
    step = DynamicPathAlignment(first_tap=-8, num_taps=20, ridge=0.0)

    series = _run(step, aligned[:, None]).values.reshape(len(aligned))

    np.testing.assert_allclose(series, _reference_dylign(aligned, -8, 20), atol=1e-9)


def test_dynamic_path_alignment_refines_to_a_fractional_delay() -> None:
    """A mover at tap 3.4 is read better with the fractional shift than at the
    whole tap 3 alone. Without the refinement (max_shift_taps=0) the variance of
    the output is smaller, which is what Eq. 10 adds over Eq. 9."""

    aligned = _reference_domino(_noisy_multipath(seed=8), -8, 20)[:, None]

    refined = _run(DynamicPathAlignment(), aligned).values
    whole_tap = _run(DynamicPathAlignment(max_shift_taps=0.0), aligned).values

    assert np.var(refined) > 1.05 * np.var(whole_tap)


# --- DominantPathAlignment -----------------------------------------------------


def test_one_path_comes_out_the_same_whatever_the_packet_offsets() -> None:
    """A single path is the dominant path, so it is moved to tap 0 and given
    amplitude 1. Every packet then looks the same, although each went in with its
    own timing offset and carrier phase."""

    csi = _with_timing_offsets(_path(np.full(_PACKETS, 2.0)))[:, None, :]

    aligned = _run(DominantPathAlignment(), csi).values

    assert np.abs(aligned - aligned[0]).max() < 1e-9


def test_dominant_path_lands_at_tap_zero_with_unit_amplitude() -> None:
    """After the alignment, the CIR has value 1 at tap 0, for every packet. This is
    the normalization of Domino (Eq. 8). It holds exactly without ridge, which
    shrinks the fit."""

    csi = _moving_scene(doppler_hz=5.0)
    steps = (
        DominantPathAlignment(first_tap=-8, num_taps=20, ridge=0.0),
        ChannelImpulseResponse(first_tap=-8, num_taps=20),
    )
    compiled = Pipeline().then(steps[0]).then(steps[1]).compile(_profile())

    cir = compiled.pour(_signal(csi)).single().values.reshape(_PACKETS, 20)

    # Tap 0 sits at column 8 of the taps -8..11.
    np.testing.assert_allclose(cir[:, 8], 1.0, atol=1e-9)


def test_packets_of_zeros_stay_zeros() -> None:
    """A packet with no signal has no path. It stays zero and does not become NaN.
    Guards against dividing by a tap 0 of zero."""

    silence = np.zeros((4, 1, len(_INDICES)), dtype=complex)
    aligned = _run(DominantPathAlignment(), silence).values

    assert np.array_equal(aligned, np.zeros_like(aligned))


def test_antennas_are_aligned_independently() -> None:
    """Every vector of subcarriers is aligned on its own, so two antennas together
    give the same as each one alone."""

    first = _with_timing_offsets(_path(np.full(20, 1.0)), seed=2)
    second = _with_timing_offsets(_path(np.full(20, -3.0), 0.5j), seed=3)
    both = np.stack([first, second], axis=1)

    together = _run(DominantPathAlignment(), both, _profile(2)).values
    together = together.reshape(20, 2, len(_INDICES))

    for antenna, alone in enumerate((first, second)):
        expected = _run(DominantPathAlignment(), alone[:, None]).values
        np.testing.assert_allclose(
            together[:, antenna], expected.reshape(20, len(_INDICES))
        )


def test_alignment_streams_like_batch() -> None:
    """Each packet is aligned alone, so the chunk size cannot change the result."""

    csi = _moving_scene(doppler_hz=5.0)[:40]
    compiled = Pipeline().then(DominantPathAlignment()).compile(_profile())
    signal = _signal(csi)

    batch = compiled.pour(signal).single()
    streamed = stream_in_chunks(compiled, signal, 7)

    np.testing.assert_allclose(streamed.values, batch.values, atol=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"first_tap": 1, "num_taps": 5}, "include tap 0"),
        ({"first_tap": -8, "num_taps": 8}, "include tap 0"),
        ({"num_taps": 0}, "num_taps must be >= 1"),
        ({"ridge": -1.0}, "ridge must be >= 0"),
        ({"shift_step_taps": 0.0}, "must be > 0"),
        ({"max_shift_taps": 0.0}, "must be > 0"),
    ],
)
def test_alignment_rejects_bad_parameters(
    kwargs: dict[str, float], message: str
) -> None:
    """Parameters that make no sense fail at compile time and say what was wrong."""

    with pytest.raises(CompileError, match=message):
        Pipeline().then(DominantPathAlignment(**kwargs)).compile(_profile())


# --- DynamicPathAlignment ------------------------------------------------------


def test_the_moving_path_is_read_out_with_its_doppler() -> None:
    """A weak path whose phase turns at 5 Hz, next to a strong static path, comes
    out of Domino and Dylign as a series that turns at 5 Hz. The timing offsets of
    every packet are gone."""

    csi = _moving_scene(doppler_hz=5.0)
    pipeline = Pipeline().then(DominantPathAlignment()).then(DynamicPathAlignment())

    out = pipeline.compile(_profile()).pour(_signal(csi)).single()

    assert _peak_frequency_hz(out.values.reshape(_PACKETS)) == pytest.approx(5.0)


def test_without_the_alignment_the_timing_offsets_hide_the_motion() -> None:
    """Dylign alone on unaligned packets does not find the 5 Hz. This is why Domino
    comes first, and it keeps the test above meaningful."""

    csi = _moving_scene(doppler_hz=5.0)

    out = _run(DynamicPathAlignment(), csi).values.reshape(_PACKETS)

    assert _peak_frequency_hz(out) != pytest.approx(5.0)


def test_the_output_drops_the_subcarrier_axis_and_is_complex() -> None:
    """One complex value per channel and time sample remains; the time and antenna
    axes are kept in order."""

    csi = np.repeat(_moving_scene(5.0), 2, axis=1)
    pipeline = Pipeline().then(DominantPathAlignment()).then(DynamicPathAlignment())

    out = pipeline.compile(_profile(2)).pour(_signal(csi, _profile(2))).single()

    assert AxisName.SUBCARRIER not in out.layout.axis_names
    assert out.layout.axis_names[0] == AxisName.TIME
    assert out.values.shape[0] == _PACKETS
    assert np.iscomplexobj(out.values)
    assert out.values.size == 2 * _PACKETS


def test_every_antenna_finds_its_own_moving_path() -> None:
    """The tap is chosen per antenna. One antenna has its mover at tap 3.4 turning at
    5 Hz, the other at tap -2 turning at 8 Hz, and each reads out its own."""

    times = np.arange(_PACKETS) / _RATE_HZ
    first = _path(0.0) + _path(3.4, 0.3 * np.exp(2j * np.pi * 5.0 * times))
    second = _path(0.0) + _path(-2.0, 0.3 * np.exp(2j * np.pi * 8.0 * times))
    csi = np.stack(
        [_with_timing_offsets(first, 1), _with_timing_offsets(second, 2)], axis=1
    )
    pipeline = Pipeline().then(DominantPathAlignment()).then(DynamicPathAlignment())

    out = pipeline.compile(_profile(2)).pour(_signal(csi, _profile(2))).single()

    values = out.values.reshape(_PACKETS, 2)
    assert _peak_frequency_hz(values[:, 0]) == pytest.approx(5.0)
    assert _peak_frequency_hz(values[:, 1]) == pytest.approx(8.0)


def test_the_subcarrier_axis_may_be_anywhere() -> None:
    """The step finds the axes by name, so it also works when the subcarrier axis
    comes before the time axis."""

    csi = _moving_scene(doppler_hz=5.0)
    layout = _profile().raw_csi_layout()
    time_axis, subcarrier_axis = layout.axes[0], layout.axes[-1]
    custom = Layout(
        (subcarrier_axis, time_axis, Axis.sized(AxisName.RX_ANTENNA, 1)),
        layout.representation,
        layout.values,
    )
    signal = create_signal(
        np.transpose(csi, (2, 0, 1)), np.arange(_PACKETS) / _RATE_HZ, custom
    )

    out = (
        Pipeline()
        .then(DynamicPathAlignment())
        .compile(_profile(), inlet=custom)
        .pour(signal)
        .single()
    )
    reference = _run(DynamicPathAlignment(), csi)

    assert out.layout.axis_names[0] == AxisName.TIME
    np.testing.assert_allclose(out.values.ravel(), reference.values.ravel())


def test_an_empty_recording_gives_an_empty_output() -> None:
    """With no samples there is no path to pick; the output is empty, not an error."""

    out = _run(DynamicPathAlignment(), np.zeros((0, 1, len(_INDICES)), complex))

    assert out.n_samples == 0
    assert AxisName.SUBCARRIER not in out.layout.axis_names


def test_dynamic_path_alignment_cannot_stream() -> None:
    """It picks the path from the whole recording, so asking for a stream fails."""

    compiled = Pipeline().then(DynamicPathAlignment()).compile(_profile())

    with pytest.raises(Exception, match="dynamic-path-alignment"):
        compiled.stream()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_taps": 0}, "num_taps must be >= 1"),
        ({"ridge": -1.0}, "ridge must be >= 0"),
        ({"shift_step_taps": 0.0}, "shift_step_taps must be > 0"),
        ({"max_shift_taps": -0.5}, "max_shift_taps must be >= 0"),
    ],
)
def test_dynamic_path_alignment_rejects_bad_parameters(
    kwargs: dict[str, float], message: str
) -> None:
    """Parameters that make no sense fail at compile time and say what was wrong."""

    with pytest.raises(CompileError, match=message):
        Pipeline().then(DynamicPathAlignment(**kwargs)).compile(_profile())


# --- ChannelImpulseResponse: first_tap and ridge ---------------------------------


def test_first_tap_may_be_negative_and_labels_the_delay_axis() -> None:
    """A CIR that starts before tap 0 recovers a path there, and its delay axis
    names the taps -3..2."""

    csi = _path(-2.0)[:, None, :]
    step = ChannelImpulseResponse(first_tap=-3, num_taps=6)

    out = _run(step, csi)

    delay_axis = out.layout.axis(AxisName.DELAY)
    assert tuple(delay_axis.coordinates) == (-3, -2, -1, 0, 1, 2)
    assert np.abs(out.values.reshape(-1, 6)[0]).argmax() == 1


def test_ridge_keeps_a_wide_tap_range_bounded() -> None:
    """Without ridge, a 60-tap fit amplifies noise by the condition number of the
    forward model. A small ridge shrinks that amplification. Guards against the
    wide fit that CIRSense uses becoming unusable."""

    rng = np.random.default_rng(0)
    noise = rng.standard_normal((50, 1, len(_INDICES))) + 0j

    plain = _run(ChannelImpulseResponse(first_tap=-30, num_taps=60), noise).values
    ridged = _run(
        ChannelImpulseResponse(first_tap=-30, num_taps=60, ridge=1e-2), noise
    ).values

    assert np.abs(ridged).max() < np.abs(plain).max()


def test_negative_ridge_is_rejected() -> None:
    """A negative ridge would make the fit unstable, so it fails at compile."""

    with pytest.raises(CompileError, match="ridge must be >= 0"):
        Pipeline().then(ChannelImpulseResponse(ridge=-1.0)).compile(_profile())
