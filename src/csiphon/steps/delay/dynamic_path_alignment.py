"""Dylign's dynamic-path alignment as a step.

Kong and Chen, "CIRSense: Rethinking Wi-Fi Sensing With Channel Impulse Response",
IEEE Trans. Mobile Comput., 2026, doi:10.1109/TMC.2026.3678326, Eq. 9 and 10.

Steps taken from the paper, after Domino:

- Find the delay tap of maximal variance (Eq. 9).
- Search the fractional delay that maximizes the variance of that tap (Eq. 10).
"""
# The CIR-fit and shift-grid settings are shared with DominantPathAlignment.
# pylint: disable=duplicate-code

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from csiphon.core.arrays import ComplexArray, as_complex_array
from csiphon.core.axes import AxisName
from csiphon.core.errors import LayoutError
from csiphon.core.layout import Layout
from csiphon.core.semantics import Representation, ValueKind
from csiphon.core.signal import Signal
from csiphon.pipeline.step import Step
from csiphon.spec import Category, LayoutEffect, StepSpec, Streaming
from csiphon.steps.delay.channel_impulse_response import (
    cir_estimator,
    fractional_shift_ramps,
)
from csiphon.steps.delay.delay_autocorrelation import (
    resolve_nfft,
    subcarrier_indices_of,
)


def _variance_of_weightings(
    weights: ComplexArray, covariance: ComplexArray
) -> ComplexArray:
    """Variance over time of `csi @ w`, for every row `w` of `weights`.

    `covariance[k, l]` is the covariance over time of subcarriers k and l. A weighted
    sum of subcarriers has variance `w @ covariance @ conj(w)`, so no per-sample
    values are needed to compare many candidate weightings.
    """

    return np.real(((weights @ covariance) * weights.conj()).sum(axis=1))


# One setting per tunable of the method justifies the attribute count.
@dataclass(frozen=True, slots=True)
class DynamicPathAlignment(Step):  # pylint: disable=too-many-instance-attributes
    """Read out the one path that moves, as Dylign does (CIRSense, Eq. 9 and 10).

    The reflection off a moving body is the path whose complex value varies most
    over time. For every channel (antenna), we:

    1. estimate the CIR and pick the tap with the largest variance over the whole
       recording (Eq. 9),
    2. refine that to a fractional delay: shift the CSI by a small fraction of a tap
       (a phase ramp across the subcarriers) and keep the shift that maximizes the
       variance of the tap (Eq. 10),
    3. return the complex value of that tap at every time sample.

    The output has no subcarrier axis. Put DominantPathAlignment before it, so the
    static paths hold still and only the moving one varies.

    The tap and the shift are chosen once from the whole recording, as in the paper.
    CIRSense crucially assumes that the optimal path is fixed during the recording:
    we identify the one dynamic path by its variation. The moving path must
    therefore stay at the same delay throughout (if it moves across taps, this stops
    working), and the step is batch-only.

    The output is the complex CIR at the maximum-variance tap plus a refined
    fractional delay.
    """

    first_tap: int = field(
        default=-30, metadata={"doc": "first tap of the CIR fit (negative: before 0)"}
    )
    num_taps: int = field(default=60, metadata={"doc": "number of taps of the CIR fit"})
    ridge: float = field(
        default=1e-2, metadata={"doc": "diagonal loading of the CIR fit (0 = none)"}
    )
    nfft: int | None = field(
        default=None,
        metadata={"doc": "DFT size (inferred from the subcarrier indices if None)"},
    )
    max_shift_taps: float = field(
        default=0.5, metadata={"doc": "largest fractional shift tried, taps"}
    )
    shift_step_taps: float = field(
        default=0.05, metadata={"doc": "spacing of the shifts tried, taps"}
    )

    spec: ClassVar[StepSpec] = StepSpec(
        name="dynamic-path-alignment",
        summary="the complex value of the delay with the most variance, per channel",
        category=Category.DELAY,
        admissible_values=(ValueKind.COMPLEX,),
        admissible_reprs=None,
        requires_axes=(AxisName.SUBCARRIER, AxisName.TIME),
        layout_effect=LayoutEffect(
            removes=(AxisName.SUBCARRIER,), note="the path that varies most"
        ),
        streaming=Streaming.UNAVAILABLE,
        streaming_note="picks the path from the whole recording",
    )

    def output_layout(self, layout: Layout) -> Layout:
        """Drop the subcarrier axis; one complex value per channel remains."""

        self.require_inputs(layout)

        # Fails at compile time if the layout does not say which subcarriers it has.
        subcarrier_indices_of(layout)

        if self.num_taps < 1:
            raise LayoutError(f"num_taps must be >= 1, got {self.num_taps}.")
        if self.ridge < 0:
            raise LayoutError(f"ridge must be >= 0, got {self.ridge}.")
        if self.max_shift_taps < 0 or self.shift_step_taps <= 0:
            raise LayoutError(
                "max_shift_taps must be >= 0 and shift_step_taps must be > 0."
            )
        return layout.remove_axes((AxisName.SUBCARRIER,)).with_representation(
            Representation.DELAY_RESPONSE
        )

    def process(self, signal: Signal, out_layout: Layout) -> Signal:
        """Pick the path of every channel and read it out."""

        time_position = signal.layout.axis_position(AxisName.TIME)
        subcarrier_position = signal.layout.axis_position(AxisName.SUBCARRIER)
        out_shape = list(signal.values.shape)
        del out_shape[subcarrier_position]
        if signal.n_samples == 0:
            return signal.with_values(
                np.empty(out_shape, dtype=np.complex128), out_layout
            )

        # Arrange the values as (time, channels, subcarriers), with all other axes
        # (antennas, ...) flattened into the channels.
        moved = np.moveaxis(
            as_complex_array(signal.values),
            (time_position, subcarrier_position),
            (0, -1),
        )
        channels = moved.reshape(moved.shape[0], -1, moved.shape[-1])

        # Every channel is read out with the same estimator and shifts, but picks its
        # own tap and shift, since the dynamic path can differ per antenna.
        estimator, phase_ramps = self._estimator_and_shift_ramps(signal.layout)
        paths = np.empty(channels.shape[:2], dtype=np.complex128)
        for channel in range(channels.shape[1]):
            paths[:, channel] = _read_out_path(
                channels[:, channel], estimator, phase_ramps
            )

        # Undo the arrangement, now without the subcarrier axis.
        out_time_position = time_position - (subcarrier_position < time_position)
        restored = np.moveaxis(paths.reshape(moved.shape[:-1]), 0, out_time_position)
        return signal.with_values(restored, out_layout)

    def _estimator_and_shift_ramps(
        self, layout: Layout
    ) -> tuple[ComplexArray, ComplexArray]:
        """The CIR estimator, and the phase ramps of the fractional shifts."""

        subcarriers = subcarrier_indices_of(layout)
        nfft = resolve_nfft(subcarriers, self.nfft)
        taps = np.arange(self.first_tap, self.first_tap + self.num_taps, dtype=float)
        estimator = cir_estimator(subcarriers, taps, nfft, self.ridge)
        phase_ramps = fractional_shift_ramps(
            subcarriers, nfft, self.max_shift_taps, self.shift_step_taps
        )
        return as_complex_array(estimator), phase_ramps


def _read_out_path(
    csi: ComplexArray, estimator: ComplexArray, phase_ramps: ComplexArray
) -> ComplexArray:
    """Return the moving path of one channel, from its CSI as (time, subcarrier)."""

    # How the subcarriers co-vary over time. The variance of every candidate
    # weighting follows from it, without building the CIR of every sample. As in
    # np.var, the variance of a complex value is the real E|x - mean|^2.
    centered = csi - csi.mean(axis=0)
    covariance = centered.T @ centered.conj() / len(csi)

    # Eq. 9: the tap (delay index) with the maximum temporal variance. After Domino
    # the RF distortions are suppressed, so the variation left comes from motion.
    strongest_tap = _variance_of_weightings(estimator, covariance).argmax()

    # Eq. 10: implement the fractional shift delta as a CSI phase ramp exp(j 2 pi k
    # delta / N) (Appendix D), and read the CIR at the chosen tap from the LS row
    # of that tap (Eq. 5 restricted to it). This is the same math as in Domino:
    #   tap[t, d] = sum_k (ls_row[k] * phase_ramps[d, k]) * csi[t, k]
    # Pick the delta that maximizes the temporal variance.
    weights = phase_ramps * estimator[strongest_tap]
    best_weighting = weights[_variance_of_weightings(weights, covariance).argmax()]

    # The path at every time sample, from Eq. 5 with the chosen shift.
    return as_complex_array(csi @ best_weighting)
